import unittest
import numpy as np
from wsp import mlp, dsl, metrics, data, oracle, methods

ACTS = ["relu", "tanh", "gelu", "silu", "linear"]


def fd_check(f, p, key, idx, h=1e-6):
    q1, q2 = mlp.copy(p), mlp.copy(p)
    if isinstance(p[key], np.ndarray):
        q1[key][idx] += h
        q2[key][idx] -= h
    else:
        q1[key] += h
        q2[key] -= h
    return (f(q1) - f(q2)) / (2 * h)


class TestMLP(unittest.TestCase):
    def test_param_gradients(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(50, 4)), rng.normal(size=50)
        for a in ACTS:
            p = mlp.init(rng, 4, 5, a)
            _, g = mlp.loss_grad(p, X, y, a)
            f = lambda q: mlp.mse(q, X, y, a)
            for key, idx in [("W1", (2, 1)), ("b1", 3), ("w2", 0), ("b2", None)]:
                num = fd_check(f, p, key, idx)
                ana = g[key][idx] if idx is not None else g[key]
                self.assertAlmostEqual(num, ana, places=5, msg=f"{a} {key}")

    def test_input_gradient(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(5, 4))
        for a in ACTS:
            p = mlp.init(rng, 4, 6, a)
            G = mlp.input_grad(p, X, a)
            e = np.zeros(4); e[2] = 1e-6
            num = (mlp.forward(p, X + e, a) - mlp.forward(p, X - e, a)) / 2e-6
            np.testing.assert_allclose(G[:, 2], num, atol=1e-5)


class TestDSL(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.X = self.rng.normal(size=(100, 4))

    def test_copy_unit_preserves_function(self):
        for a in ACTS:
            p = mlp.init(self.rng, 4, 6, a)
            q = dsl.apply(p, [{"op": "copy_unit", "src": 1, "dst": 4}], self.rng, a)
            # dst's old contribution is removed, so compare against p with unit 4 zeroed
            p0 = dsl.apply(p, [{"op": "zero_unit", "unit": 4}], self.rng, a)
            np.testing.assert_allclose(mlp.forward(q, self.X, a), mlp.forward(p0, self.X, a), atol=1e-12)

    def test_odd_symmetry(self):
        p = mlp.init(self.rng, 4, 6, "tanh")
        q = dsl.apply(p, [{"op": "negate_in", "unit": 2}, {"op": "scale_out", "unit": 2, "factor": -1.0}], self.rng, "tanh")
        np.testing.assert_allclose(mlp.forward(q, self.X, "tanh"), mlp.forward(p, self.X, "tanh"), atol=1e-12)

    def test_invalid_programs(self):
        p = mlp.init(self.rng, 4, 6, "relu")
        bad = [[], [{"op": "nope"}], [{"op": "zero_unit", "unit": 6}],
               [{"op": "scale_out", "unit": 0, "factor": 3.0}],
               [{"op": "zero_unit", "unit": 0, "extra": 1}],
               [{"op": "zero_unit", "unit": True}], [{"op": "zero_unit", "unit": 0}] * 5]
        for prog in bad:
            with self.assertRaises(dsl.InvalidProgram):
                dsl.apply(p, prog, self.rng, "relu")

    def test_random_programs_valid(self):
        for _ in range(200):
            dsl.validate(dsl.random_program(self.rng, 6, 4), 6, 4)


class TestMetrics(unittest.TestCase):
    def test_packing(self):
        pts = np.array([[0.0], [1.0], [1.05], [3.0]])
        Dm = np.abs(pts - pts.T)
        self.assertEqual(metrics.packing(Dm, 0.5), 3)
        self.assertEqual(metrics.packing(Dm, 2.5), 2)
        self.assertEqual(metrics.packing(Dm, 10), 1)


class TestOracleRecovery(unittest.TestCase):
    def test_linear_head_pair_gradient_reaches_t3(self):
        """In the linear class the pair search must recover >= 95% of the exact T3
        diameter; this validates the augmented-Lagrangian search and the metric."""
        d = data.make("linear", 0, 2000)
        f0 = {"W1": np.eye(6), "b1": np.zeros(6), "w2": np.zeros(6), "b2": 0.0}
        dsl.refit_head(f0, *d["search"], "linear")
        cfg = {"eps_rel": 0.10, "grad_steps": 3000, "al_mu": 50.0, "grad_lr": 0.01,
               "grad_init_noise": 0.05}
        ctx = methods.Ctx(d, "linear", f0, cfg, np.random.default_rng(0))
        D_exact, D_p = oracle.head_diameter(f0, *d["search"], d["q_audit"][0], "linear", ctx.cap)
        arch, _, _ = methods.diverse_gradient(ctx, 3000 * 4, 2, keys=("w2", "b2"))
        self.assertEqual(len(arch), 2)
        Xq = d["q_audit"][0]
        D_found = np.sqrt(np.mean((mlp.forward(arch[0], Xq, "linear") - mlp.forward(arch[1], Xq, "linear")) ** 2))
        self.assertGreater(D_exact / D_p, 3.0)  # Q exposes the correlated pairs
        self.assertGreater(D_found / D_exact, 0.95)
        self.assertLessEqual(D_found / D_exact, 1.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
