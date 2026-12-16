import unittest
import numpy as np
from wsp import symbolic, nam, data


class TestSymbolic(unittest.TestCase):
    def test_known_functions(self):
        x = symbolic.GRID
        cases = {"lin": 0.7 * x, "tanh": 1.3 * np.tanh(1.5 * x), "quad": 0.2 * x + 0.4 * x ** 2,
                 "flat": np.zeros_like(x) + 2.0}
        for name, y in cases.items():
            f = symbolic.fit(y)
            self.assertGreaterEqual(f["r2"], 0.98, (name, f))
        self.assertIn("tanh(1.5x)", symbolic.fit(cases["tanh"])["expr"])
        self.assertEqual(symbolic.fit(cases["flat"])["expr"], "0 (flat)")

    def test_weights_only_and_consistent(self):
        d = data.make("nonlinear", 1, 500)
        rng = np.random.default_rng(1)
        p = nam.init(rng, 6, 8, "tanh")
        nam.train(p, *d["train"], "tanh", 500, lr=0.02)
        X = np.zeros((len(symbolic.GRID), 6)); X[:, 2] = symbolic.GRID
        np.testing.assert_allclose(symbolic.shape_on_grid(p, 2), nam.shapes(p, X, None)[:, 2], atol=1e-10)
        desc = symbolic.describe(p)
        self.assertEqual(len(desc), 6)
        self.assertTrue(all(0 <= r["fit_r2"] <= 1 for r in desc))


if __name__ == "__main__":
    unittest.main()
