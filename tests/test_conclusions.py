import unittest
import numpy as np
from wsp import core, classes, conclusions as C, nam, data
from tests.test_classes import trained_nam


class PDPOnly(classes.AdditiveClass):
    """Same model, but effect curves from the generic partial-dependence default."""
    component = core.ModelClass.component


class TestAgreement(unittest.TestCase):
    def test_importance_matches_nam_code(self):
        mc = classes.AdditiveClass()
        p0, d = trained_nam(0, "tanh")
        X = d["train"][0]
        np.testing.assert_allclose(C.Importance().values(mc, p0, X), nam.importance(p0, X, None), rtol=1e-6)
        np.testing.assert_allclose(C.Importance().values(mc, p0), mc.importance(p0), rtol=1e-6)

    def test_pdp_default_recovers_additive_curves(self):
        mc, pd_ = classes.AdditiveClass(), PDPOnly()
        p0, _ = trained_nam(1, "relu")
        t = np.linspace(-2, 2, 21)
        for j in range(6):
            a = mc.component(p0, j, t); b = pd_.component(p0, j, t)
            np.testing.assert_allclose(a - a.mean(), b - b.mean(), atol=1e-8)   # equal up to a constant
        A = C.default_audit(6)
        self.assertEqual([c["key"] for c in A.make(mc, p0)], [c["key"] for c in A.make(pd_, p0)])


class Curve(core.ModelClass):
    """Toy model whose feature effects are given functions (for shape tests)."""
    def __init__(self, fns): self.fns = fns
    def n_features(self, p): return len(p)
    def component(self, p, j, t, X=None): return p[j](np.asarray(t, float))
    def predict(self, p, X): return sum(p[j](X[:, j]) for j in range(len(p)))


class TestShape(unittest.TestCase):
    def setUp(self):
        self.mc = Curve(None)
        self.S = C.Shape(min_share=0.0)

    def keys(self, p):
        return {c["key"]: c for c in self.S.make(self.mc, p)}

    def test_threshold_and_monotone(self):
        p = [lambda t: np.tanh(4 * (t - 0.5)), lambda t: 0.5 * t]
        k = self.keys(p)
        self.assertIn("mono:0+", k); self.assertIn("thr:0", k); self.assertAlmostEqual(k["thr:0"]["t0"], 0.5, delta=0.06)
        self.assertIn("mono:1+", k); self.assertNotIn("thr:1", k)          # linear: no threshold
        moved = [lambda t: np.tanh(4 * (t + 0.3)), p[1]]                  # threshold moved by 0.8
        self.assertEqual(self.S.broken(self.mc, moved, list(k.values())), ["thr:0"])
        near = [lambda t: np.tanh(4 * (t - 0.6)), p[1]]                   # moved 0.1 < delta
        self.assertEqual(self.S.broken(self.mc, near, list(k.values())), [])

    def test_peak(self):
        p = [lambda t: -(t - 0.4) ** 2, lambda t: t]
        k = self.keys(p)
        self.assertIn("peak:0+", k); self.assertAlmostEqual(k["peak:0+"]["t0"], 0.4, delta=0.06)
        flat_end = [lambda t: -(t - 3.0) ** 2, p[1]]                      # optimum leaves the range
        self.assertIn("peak:0+", self.S.broken(self.mc, flat_end, [k["peak:0+"]]))


class TestDecision(unittest.TestCase):
    def test_decision_points(self):
        mc = classes.LinearClass()
        p0 = {"beta": np.array([1.0, 0.0]), "b": 0.0}
        Z = np.array([[0.5, 0], [-0.5, 0], [0.01, 0]])
        D = C.Decision(Z, tau=0.0, min_margin=0.05)
        keys = [c["key"] for c in D.make(mc, p0)]
        self.assertEqual(keys, ["dec:0+", "dec:1-"])                      # point 2 below margin
        p = {"beta": np.array([1.0, 0.0]), "b": -0.6}
        self.assertEqual(D.broken(mc, p, D.make(mc, p0)), ["dec:0+"])


class TestCoreWithAudit(unittest.TestCase):
    def test_search_and_verify(self):
        from wsp.strategy import compile_strategy
        mc = classes.AdditiveClass()
        p0, d = trained_nam(2, "tanh")
        X, y = d["train"]
        A = C.default_audit(6)
        concl = A.make(mc, p0)
        self.assertTrue(any(c["family"] == "shape" for c in concl))
        L0 = float(np.mean((mc.predict(p0, X) - y) ** 2))
        res = core.run_search(mc, p0, core.PriorJudge(mc, L0, 0.08, "stationary"),
                              compile_strategy(core.GENERIC_RANDOM_WALK), 200, 0, concl,
                              lambda f, c, b: core.GenericState(mc, f, c, b, A), audit=A)
        v = core.verify_on_test(mc, p0, res["archive"], *d["val"], 0.08, audit=A)
        self.assertGreater(res["passed"], 0)
        self.assertTrue(set(v["best_eps"]) <= set(v["test_keys"]))


if __name__ == "__main__":
    unittest.main()
