import itertools, unittest
import numpy as np
from wsp import core, classes, nam, nam_dsl, data


def trained_nam(seed=0, act="tanh", h=8, steps=600):
    d = data.make("nonlinear", seed, 600)
    rng = np.random.default_rng(seed)
    p = nam.init(rng, 6, h, act)
    nam.train(p, *d["train"], act, steps, lr=0.02)
    return p, d


class TestLinearCertificate(unittest.TestCase):
    def test_exact_on_box(self):
        mc = classes.LinearClass()
        rng = np.random.default_rng(0)
        for _ in range(50):
            p0 = {"beta": rng.normal(size=4), "b": float(rng.normal())}
            p = {"beta": p0["beta"] + rng.normal(size=4) * 0.3, "b": p0["b"] + float(rng.normal()) * 0.1}
            lo, hi = -rng.uniform(1, 3, 4), rng.uniform(1, 3, 4)
            corners = np.array([[hi[j] if c[j] else lo[j] for j in range(4)] for c in itertools.product([0, 1], repeat=4)])
            true = np.max(np.abs(mc.predict(p, corners) - mc.predict(p0, corners)))
            self.assertAlmostEqual(mc.sup_diff(p0, p, (lo, hi)), true, places=10)


class TestAdditiveCertificate(unittest.TestCase):
    def test_bound_never_violated(self):
        mc = classes.AdditiveClass(n_grid=101)          # coarse grid: the Lipschitz term must cover gaps
        rng = np.random.default_rng(1)
        for act in ["tanh", "relu"]:
            p0, d = trained_nam(1, act)
            lo, hi = d["train"][0].min(0), d["train"][0].max(0)
            for _ in range(25):
                prog = nam_dsl.random_program(rng, 6, 8)
                p = nam_dsl.apply(p0, prog, int(rng.integers(1e6)))
                bound = mc.sup_diff(p0, p, (lo, hi))
                X = rng.uniform(lo, hi, size=(4000, 6))
                worst = np.max(np.abs(mc.predict(p, X) - mc.predict(p0, X)))
                # dense 1-D sweeps per feature with others at random points
                for j in range(6):
                    S = np.tile(X[:20], (200, 1)); S[:, j] = np.repeat(np.linspace(lo[j], hi[j], 200), 20)
                    worst = max(worst, np.max(np.abs(mc.predict(p, S) - mc.predict(p0, S))))
                self.assertLessEqual(worst, bound + 1e-9, (act, prog))

    def test_certified_judge_implies_loss_bound(self):
        mc = classes.AdditiveClass()
        p0, d = trained_nam(2, "tanh")
        X, y = d["train"]
        L0 = float(np.mean((mc.predict(p0, X) - y) ** 2))
        judge = core.CertifiedJudge(mc, (X.min(0), X.max(0)), L0, 0.08)
        rng = np.random.default_rng(3)
        hits = 0
        for _ in range(200):
            prog = [{"op": "scale_shape", "feature": int(rng.integers(6)), "factor": float(rng.uniform(0.9, 1.1))}]
            p = nam_dsl.apply(p0, prog, 0)
            if judge(p0, p):
                hits += 1
                L = float(np.mean((mc.predict(p, X) - y) ** 2))
                self.assertLessEqual(L, L0 * 1.08 + 1e-12)
        self.assertGreater(hits, 0)

    def test_prior_importance_tracks_data_importance(self):
        mc = classes.AdditiveClass()
        p0, d = trained_nam(4, "tanh", steps=800)
        from scipy.stats import spearmanr
        r = spearmanr(mc.importance(p0), mc.importance(p0, d["train"][0])).correlation
        self.assertGreater(r, 0.7)


class TestPriorJudge(unittest.TestCase):
    def test_additive_prior_rms_matches_monte_carlo(self):
        mc = classes.AdditiveClass()
        p0, _ = trained_nam(5, "relu")
        rng = np.random.default_rng(6)
        Z = rng.normal(size=(400000, 6))
        for _ in range(5):
            p = nam_dsl.apply(p0, nam_dsl.random_program(rng, 6, 8), int(rng.integers(1e6)))
            mcv = float(np.sqrt(np.mean((mc.predict(p, Z) - mc.predict(p0, Z)) ** 2)))
            self.assertAlmostEqual(mc.prior_rms_diff(p0, p), mcv, delta=0.01 * mcv + 1e-6)

    def test_linear_prior_rms_exact(self):
        mc = classes.LinearClass()
        p0 = {"beta": np.array([1.0, -2.0]), "b": 0.5}
        p = {"beta": np.array([1.3, -2.0]), "b": 0.1}
        self.assertAlmostEqual(mc.prior_rms_diff(p0, p), 0.5)

    def test_targeted_stop(self):
        from wsp.strategy import compile_strategy
        mc = classes.LinearClass()
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 3)); y = X @ np.array([1.0, 0.97, 0.1]) + rng.normal(size=500) * 0.3
        p0 = mc.fit(X, y)
        concl = mc.conclusions(p0)
        target = "order:0>1"
        self.assertIn(target, [mc.key(c) for c in concl])
        judge = core.PriorJudge(mc, float(np.mean((mc.predict(p0, X) - y) ** 2)), 0.08, "stationary")
        res = core.run_search(mc, p0, judge, compile_strategy(core.GENERIC_RANDOM_WALK), 2000, 0, concl,
                              lambda f, c, b: core.GenericState(mc, f, c, b), stop_on=target)
        self.assertIsNotNone(res["hit_at"])
        self.assertIn(target, mc.flips(res["archive"][-1], concl))


class TestGenericLoop(unittest.TestCase):
    def test_random_walk_runs_for_both_classes(self):
        from wsp.strategy import compile_strategy
        prop = compile_strategy(core.GENERIC_RANDOM_WALK)
        d = data.make("linear", 0, 500)
        X, y = d["train"]
        for mc, p0 in [(classes.LinearClass(), classes.LinearClass().fit(X, y)), (classes.AdditiveClass(), trained_nam(0)[0])]:
            if mc.name == "additive":
                d2 = data.make("nonlinear", 0, 600); X, y = d2["train"]
            L0 = float(np.mean((mc.predict(p0, X) - y) ** 2))
            judge = core.CertifiedJudge(mc, (X.min(0), X.max(0)), L0, 0.08)
            concl = mc.conclusions(p0)
            res = core.run_search(mc, p0, judge, prop, 200, 0, concl, lambda f, c, b: core.GenericState(mc, f, c, b))
            self.assertEqual(res["invalid"], 0, mc.name)
            self.assertGreater(res["passed"], 0, mc.name)


if __name__ == "__main__":
    unittest.main()
