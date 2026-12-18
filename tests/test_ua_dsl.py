import unittest
import numpy as np
from wsp import nam, mlp, nam_dsl, ua_dsl as U


def _nam(seed=0, d=4, h=5):
    rng = np.random.default_rng(seed)
    p = nam.init(rng, d, h, "tanh")
    p["V"] = rng.normal(size=(d, h))
    p["b"] = 0.3
    p["A"][1, 2] = nam.ACTS.index("gelu")
    return p, rng.normal(size=(50, d))


class TestUADSL(unittest.TestCase):
    def test_views_reproduce_forward(self):
        p, X = _nam()
        np.testing.assert_allclose(U.forward(U.from_nam(p), X), nam.forward(p, X, None), atol=1e-12)
        rng = np.random.default_rng(1)
        m = mlp.init(rng, 4, 7, "relu")
        m["b2"] = 0.2
        np.testing.assert_allclose(U.forward(U.from_mlp(m, "relu"), X), mlp.forward(m, X, "relu"), atol=1e-12)

    def test_roundtrip(self):
        p, X = _nam()
        q = U.to_nam(U.from_nam(p), p)
        for k in p:
            np.testing.assert_array_equal(q[k], p[k])

    def test_subsumes_old_nam_ops(self):
        p, X = _nam()
        j, k, h = 2, 3, p["W"].shape[1]
        u = j * h + k
        cases = [
            ({"op": "scale_shape", "feature": j, "factor": 0.4}, {"op": "scale_out", "units": f"feature:{j}", "factor": 0.4}),
            ({"op": "flatten", "feature": j}, {"op": "scale_out", "units": f"feature:{j}", "factor": 0.0}),
            ({"op": "flip", "feature": j}, {"op": "scale_out", "units": f"feature:{j}", "factor": -1.0}),
            ({"op": "zero_unit", "feature": j, "unit": k}, {"op": "scale_out", "units": [u], "factor": 0.0}),
            ({"op": "scale_unit_output", "feature": j, "unit": k, "factor": 1.7}, {"op": "scale_out", "units": [u], "factor": 1.7}),
            ({"op": "sharpen", "feature": j, "factor": 2.0}, {"op": "scale_in", "units": f"feature:{j}", "feature": "all", "factor": 2.0}),
            ({"op": "smooth", "feature": j, "factor": 0.5}, {"op": "scale_in", "units": f"feature:{j}", "feature": "all", "factor": 0.5}),
            ({"op": "scale_unit_input", "feature": j, "unit": k, "factor": -1.5}, {"op": "scale_in", "units": [u], "feature": j, "factor": -1.5}),
            ({"op": "shift_input", "feature": j, "delta": 0.7}, {"op": "shift_in", "units": f"feature:{j}", "feature": j, "delta": 0.7}),
            ({"op": "shift_unit", "feature": j, "unit": k, "delta": -0.4}, {"op": "shift_unit", "units": [u], "delta": -0.4}),
            ({"op": "shift_bias", "delta": 0.25}, {"op": "shift_bias", "delta": 0.25}),
        ]
        for old, new in cases:
            a = nam_dsl.apply(p, [old], 0)
            b = U.apply_nam(p, [new])
            np.testing.assert_allclose(nam.forward(a, X, None), nam.forward(b, X, None), atol=1e-12, err_msg=old["op"])

    def test_shift_in_moves_curve_on_mlp(self):
        rng = np.random.default_rng(2)
        m = mlp.init(rng, 3, 6, "tanh")
        X = rng.normal(size=(30, 3))
        Xs = X.copy()
        Xs[:, 1] -= 0.5
        q = U.apply_mlp(m, "tanh", [{"op": "shift_in", "units": "all", "feature": 1, "delta": 0.5}])
        np.testing.assert_allclose(mlp.forward(q, X, "tanh"), mlp.forward(m, Xs, "tanh"), atol=1e-12)

    def test_does_not_mutate_and_mlp_owner(self):
        rng = np.random.default_rng(3)
        m = mlp.init(rng, 3, 6, "tanh")
        before = mlp.copy(m)
        v = U.from_mlp(m, "tanh")
        self.assertTrue((v["owner"] == np.abs(m["W1"]).argmax(1)).all())
        U.apply_mlp(m, "tanh", [{"op": "scale_out", "units": "all", "factor": 2.0}])
        for k in m:
            np.testing.assert_array_equal(m[k], before[k])

    def test_invalid_programs(self):
        p, X = _nam()
        v = U.from_nam(p)
        bad = [
            [], "x", [{"op": "nope"}],
            [{"op": "scale_out", "units": "all", "factor": 3.5}],
            [{"op": "scale_out", "units": "all", "factor": float("nan")}],
            [{"op": "scale_out", "units": "all"}],
            [{"op": "scale_out", "units": [0, 0], "factor": 1.0}],
            [{"op": "scale_out", "units": [999], "factor": 1.0}],
            [{"op": "scale_out", "units": [], "factor": 1.0}],
            [{"op": "scale_out", "units": "feature:9", "factor": 1.0}],
            [{"op": "scale_out", "units": "feature:x", "factor": 1.0}],
            [{"op": "shift_in", "units": "all", "feature": "all", "delta": 0.1}],
            [{"op": "shift_in", "units": "all", "feature": True, "delta": 0.1}],
            [{"op": "shift_bias", "delta": 2.5}],
            [{"op": "shift_bias", "delta": 0.1}] * (U.DEFAULT_MAX_LEN + 1),
        ]
        for prog in bad:
            with self.assertRaises(U.InvalidProgram, msg=repr(prog)):
                U.apply_view(v, prog)
        U.apply_view(v, [{"op": "shift_bias", "delta": 0.1}] * 5, max_len=5)

    def test_random_programs_are_valid_and_scale_in_keeps_support(self):
        p, X = _nam()
        v = U.from_nam(p)
        rng = np.random.default_rng(4)
        for _ in range(200):
            prog = U.random_program(rng, v, 5)
            q = U.apply_view(v, prog, 5)
            off = q["W"].copy()
            for j in range(v["W"].shape[1]):
                off[v["owner"] == j, j] = 0.0
            self.assertEqual(np.abs(off).max(), 0.0)
            self.assertTrue(np.isfinite(U.forward(q, X)).all())

    def test_search_space_counts(self):
        s = U.search_space(n_units=32, d=6, max_len=3)
        self.assertGreater(s["programs"], s["commands"] ** 3)


if __name__ == "__main__":
    unittest.main()
