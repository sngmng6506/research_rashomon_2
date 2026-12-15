import unittest, json
import numpy as np
from wsp import strategy, nam, data


def instance(seed=99, act="tanh"):
    d = data.make("nonlinear", seed, 600)
    rng = np.random.default_rng(seed)
    f0 = nam.init(rng, 6, 8, act)
    nam.train(f0, *d["train"], act, 800, lr=0.02)
    return (f0, d, act, seed)


CFG = {"eps_search": 0.08, "sign_min_share": 0.05, "order_min_share": 0.05, "budget_passes": 120}


class TestSandbox(unittest.TestCase):
    def test_rejects(self):
        bad = ["import os\ndef propose(s, r): return []",
               "def propose(s, r): return open('x')",
               "def propose(s, r): return s.__class__",
               "def propose(s, r): return '{0.__class__}'.format(s)",
               "def propose(s, r): return np.save('x', 1)",
               "def f(s, r): return []",
               "def propose(s, r): return eval('1')"]
        for src in bad:
            with self.assertRaises(strategy.StrategyRejected, msg=src):
                strategy.check_source(src)

    def test_seed_and_hand_run(self):
        inst = [instance()]
        for src in [strategy.SEED_STRATEGY, strategy.HAND_HEURISTIC]:
            sc, det = strategy.evaluate(src, inst, CFG, timeout_s=120)
            self.assertEqual(det["status"], "ok", det)
            self.assertGreaterEqual(sc, 0.0)
            self.assertEqual(det["invalid"][0], 0)

    def test_crash_and_timeout_contained(self):
        inst = [instance()]
        sc, det = strategy.evaluate("def propose(s, r):\n    return 1/0\n", inst, CFG, timeout_s=60)
        self.assertEqual(det["status"], "ok")
        self.assertEqual(sc, 0.0)
        self.assertGreater(det["errors"][0], 0)
        sc, det = strategy.evaluate("def propose(s, r):\n    while True:\n        pass\n", inst, CFG, timeout_s=10, cpu_s=5)
        self.assertIn(det["status"], ("timeout", "error"))
        self.assertEqual(sc, 0.0)

    def test_state_has_no_data(self):
        f0, d, act, seed = instance()
        st = strategy.State(f0, nam.conclusions(f0, d["search"][0], act), 100, strategy.ops_spec(6, 8))
        names = set(vars(st))
        self.assertTrue(names <= {"d", "h", "activations", "ops", "conclusions", "archive", "history", "broken", "budget_left"})


if __name__ == "__main__":
    unittest.main()


class TestRngApi(unittest.TestCase):
    def test_numpy_like(self):
        r = strategy.Rng(0)
        self.assertIn(r.choice([3, 4, 5], p=[0.2, 0.3, 0.5]), [3, 4, 5])
        self.assertEqual(len(r.choice(10, size=3, replace=False)), 3)
        x = [1, 2, 3, 4]; r.shuffle(x); self.assertEqual(sorted(x), [1, 2, 3, 4])
        self.assertEqual(sorted(r.permutation(5)), [0, 1, 2, 3, 4])
        self.assertEqual(len(r.integers(0, 5, size=4)), 4)
        self.assertIsInstance(r.integers(0, 5), int)
