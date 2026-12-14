import unittest
import numpy as np
from wsp import nam, nam_oracle, nam_dsl, data


class TestNAM(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(40, 3)), rng.normal(size=40)
        for a in ["tanh", "relu"]:
            p = nam.init(rng, 3, 4, a)
            _, g = nam.loss_grad(p, X, y, a)
            for k, idx in [("W", (1, 2)), ("C", (0, 1)), ("V", (2, 3)), ("b", None)]:
                q1, q2 = nam.copy(p), nam.copy(p)
                if idx is None:
                    q1[k] += 1e-6; q2[k] -= 1e-6
                    ana = g[k]
                else:
                    q1[k][idx] += 1e-6; q2[k][idx] -= 1e-6
                    ana = g[k][idx]
                num = (nam.mse(q1, X, y, a) - nam.mse(q2, X, y, a)) / 2e-6
                self.assertAlmostEqual(num, ana, places=5, msg=f"{a} {k}")


class TestTRS(unittest.TestCase):
    def test_against_sampling(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            n = 5
            B = rng.normal(size=(n, n)); A = (B + B.T) / 2
            g = rng.normal(size=n) * rng.choice([0.0, 1.0])
            r = rng.uniform(0.5, 2)
            val = nam_oracle.trs_max(A, g, r)
            Z = rng.normal(size=(20000, n))
            Z = Z / np.linalg.norm(Z, axis=1, keepdims=True) * r * rng.uniform(0, 1, (20000, 1)) ** (1 / n)
            samp = np.max(np.einsum("ni,ij,nj->n", Z, A, Z) + 2 * Z @ g)
            self.assertGreaterEqual(val + 1e-8, samp)
            self.assertLess(val - samp, 0.25 * (abs(val) + 1))


class TestHeadOracle(unittest.TestCase):
    def setUp(self):
        d = data.make("linear", 3, 800)
        rng = np.random.default_rng(3)
        self.f0 = nam.init(rng, 6, 6, "tanh")
        nam.train(self.f0, *d["train"], "tanh", 800, lr=0.02)
        self.X, self.y = d["search"]
        self.hc = nam_oracle.HeadClass(self.f0, self.X, self.y, "tanh")

    def test_sampled_violations_not_below_eps_star(self):
        """Any sampled head-class member that violates a conclusion must have
        relative loss slack >= eps* (eps* is the exact minimum)."""
        rng = np.random.default_rng(4)
        concl = nam.conclusions(self.f0, self.X, "tanh")
        D = self.hc.T.shape[1]
        estars = {nam.key(c): self.hc.eps_star(c, 0.3) for c in concl}
        H = nam.hidden(self.f0, self.X, "tanh")
        for _ in range(3000):
            z = rng.normal(size=D) * rng.uniform(0, 0.6) / np.sqrt(D)
            beta = self.hc.beta_ls + self.hc.T @ z
            p = nam.copy(self.f0)
            p["V"] = beta[:-1].reshape(6, 6); p["b"] = beta[-1]
            eps = nam.mse(p, self.X, self.y, "tanh") / self.hc.L0 - 1
            I, s = nam.importance(p, self.X, "tanh"), nam.direction(p, self.X, "tanh")
            for c in concl:
                if not nam.holds(c, I, s) and eps <= 0.3:
                    self.assertGreaterEqual(eps + 2e-3, estars[nam.key(c)], nam.key(c))


class TestDSL(unittest.TestCase):
    def test_replay_and_repair(self):
        rng = np.random.default_rng(5)
        X, y = rng.normal(size=(200, 4)), rng.normal(size=200)
        p = nam.init(rng, 4, 5, "tanh")
        prog = [{"op": "perturb_shape", "feature": 1, "sigma": 0.5}, {"op": "flatten", "feature": 2}]
        a, b = nam_dsl.apply(p, prog, 7), nam_dsl.apply(p, prog, 7)
        np.testing.assert_array_equal(a["W"], b["W"])
        L_before = nam.mse(a, X, y, "tanh")
        nam_dsl.repair(a, X, y, "tanh", nam_dsl.touched(prog), 0, 0.01)
        self.assertLessEqual(nam.mse(a, X, y, "tanh"), L_before + 1e-12)
        self.assertTrue(np.all(a["V"][2] == 0))   # frozen feature stays edited

    def test_invalid(self):
        for prog in [[], [{"op": "flatten", "feature": 9}], [{"op": "smooth", "feature": 0, "factor": 2.0}],
                     [{"op": "flip", "feature": 0}] * 4]:
            with self.assertRaises(nam_dsl.InvalidProgram):
                nam_dsl.validate(prog, 4, 5)


class TestActivationEdits(unittest.TestCase):
    def test_mixed_activation_gradients_and_edit(self):
        rng = np.random.default_rng(9)
        X, y = rng.normal(size=(60, 3)), rng.normal(size=60)
        p = nam.init(rng, 3, 4, "tanh")
        p = nam_dsl.apply(p, [{"op": "set_unit_activation", "feature": 0, "unit": 1, "act": "relu"},
                              {"op": "set_feature_activation", "feature": 2, "act": "silu"}], 0)
        self.assertEqual(p["A"][0, 1], nam.ACTS.index("relu"))
        self.assertTrue(np.all(p["A"][2] == nam.ACTS.index("silu")))
        _, g = nam.loss_grad(p, X, y, None)
        for k, idx in [("W", (0, 1)), ("C", (2, 3)), ("W", (2, 0))]:
            q1, q2 = nam.copy(p), nam.copy(p)
            q1[k][idx] += 1e-6; q2[k][idx] -= 1e-6
            num = (nam.mse(q1, X, y, None) - nam.mse(q2, X, y, None)) / 2e-6
            self.assertAlmostEqual(num, g[k][idx], places=5)
        with self.assertRaises(nam_dsl.InvalidProgram):
            nam_dsl.validate([{"op": "set_feature_activation", "feature": 0, "act": "sigmoid"}], 3, 4)
        L = nam.mse(p, X, y, None)
        nam.train(p, X, y, None, 50, lr=0.01)
        self.assertLess(nam.mse(p, X, y, None), L)
        self.assertEqual(p["A"].dtype.kind, "i")


if __name__ == "__main__":
    unittest.main()
