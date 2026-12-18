import unittest
import numpy as np
from wsp import core, mlp, ua_dsl as U
from wsp.mlp_class import MLPClass


def _model(seed=0, d=4, H=8, act="tanh", scale=1.0):
    rng = np.random.default_rng(seed)
    p = mlp.init(rng, d, H, act)
    p["W1"] *= scale
    p["w2"] = rng.normal(size=H)
    p["b2"] = 0.1
    return p


class TestMLPClass(unittest.TestCase):
    def test_invalid_program_maps_to_core_error(self):
        mc = MLPClass()
        with self.assertRaises(core.InvalidProgram):
            mc.apply(_model(), [{"op": "scale_out", "units": "all", "factor": 9.0}], 0)

    def test_sup_diff_is_sound_and_zero_for_identity(self):
        rng = np.random.default_rng(1)
        for act in ("tanh", "relu", "gelu", "silu"):
            mc = MLPClass(act)
            p0 = _model(2, act=act)
            lo, hi = -3 * np.ones(4), 3 * np.ones(4)
            self.assertEqual(mc.sup_diff(p0, mc.copy(p0), (lo, hi)), 0.0)
            corners = np.array([[lo[j] if (m >> j) & 1 else hi[j] for j in range(4)] for m in range(16)])
            pts = np.vstack([rng.uniform(lo, hi, size=(4000, 4)), corners])
            view = U.from_mlp(p0, act)
            for _ in range(60):
                p = mc.apply(p0, U.random_program(rng, view, 3), 0)
                true = np.max(np.abs(mc.predict(p, pts) - mc.predict(p0, pts)))
                self.assertLessEqual(true, mc.sup_diff(p0, p, (lo, hi)) + 1e-9, act)

    def test_importance_and_direction_match_linear_limit(self):
        mc = MLPClass()
        p = _model(3, d=3, H=6, scale=0.01)
        p["b1"][:] = 0.0
        beta = (p["w2"][:, None] * p["W1"]).sum(0)
        np.testing.assert_allclose(mc.importance(p), beta ** 2, rtol=0.02)
        np.testing.assert_allclose(mc.direction(p), beta, rtol=0.02)

    def test_importance_matches_independent_pd_with_data(self):
        mc = MLPClass()
        p = _model(4)
        rng = np.random.default_rng(5)
        X = rng.normal(size=(300, 4))
        I = mc.importance(p, X)
        idx = np.unique(np.linspace(0, 299, 48).astype(int))
        for j in range(4):
            vals = []
            for t in X[idx, j]:
                B = X[:256].copy()
                B[:, j] = t
                vals.append(mlp.forward(p, B, "tanh").mean())
            self.assertAlmostEqual(I[j], float(np.var(vals)), places=10)

    def test_conclusions_and_flips(self):
        mc = MLPClass()
        p = _model(6)
        concl = mc.conclusions(p)
        self.assertTrue(any(c["type"] == "top1" for c in concl))
        self.assertEqual(mc.flips(p, concl), [])
        q = mc.apply(p, [{"op": "scale_out", "units": "all", "factor": -1.0}], 0)
        flipped = mc.flips(q, concl)
        self.assertTrue(all(k.startswith("sign:") for k in flipped) and len(flipped) > 0)

    def test_describe_and_ops(self):
        mc = MLPClass()
        p = _model(7)
        self.assertIn("importance share", mc.describe(p))
        self.assertEqual(len(mc.describe(p, "weights").splitlines()), p["W1"].shape[0] + 1)
        self.assertEqual(set(mc.ops(p)), set(U.OPS))
        self.assertEqual(set(mc.small_ops()), set(U.OPS))

    def test_search_loop_runs(self):
        rng = np.random.default_rng(8)
        mc = MLPClass()
        p0 = _model(9)
        X = rng.normal(size=(400, 4))
        y = mc.predict(p0, X) + 0.3 * rng.normal(size=400)
        concl = mc.conclusions(p0)
        judge = core.LabeledJudge(mc, p0, X, y, 0.3)
        view = U.from_mlp(p0, "tanh")

        def propose(state, r):
            return [(0, U.random_program(rng, view, 3)) for _ in range(6)]

        res = core.run_search(mc, p0, judge, propose, 40, 0,
                              concl, lambda f, c, b: core.GenericState(mc, f, c, b), audit_X=X)
        self.assertGreater(res["proposals"], 0)
        self.assertEqual(len(res["archive"]), 1 + res["passed"])


if __name__ == "__main__":
    unittest.main()
