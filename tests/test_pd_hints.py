import unittest
import numpy as np
from wsp import core, mlp, conclusions as C, pd_hints as H
from wsp.mlp_class import MLPClass


def _setup(scale=0.05, seed=0):
    rng = np.random.default_rng(seed)
    p = mlp.init(rng, 4, 8, "tanh")
    p["W1"] = rng.normal(size=(8, 4)) * scale
    p["b1"][:] = 0.0
    p["w2"] = rng.normal(size=8) * 20
    mc = MLPClass()
    X = rng.normal(size=(400, 4))
    audit = C.AuditSet([C.Importance(), C.Direction()])
    concl = audit.make(mc, p, X)
    return mc, p, X, audit, concl


class TestPDHints(unittest.TestCase):
    def test_probe_table_signs_and_estimate(self):
        mc, p, X, audit, concl = _setup()
        top = [c for c in concl if c["type"] == "top1"][0]
        m0, R, rows = H.probe_table(mc, audit, top, p, p, X)
        self.assertGreater(m0, 0)
        self.assertIn(top["j"], R)
        r = [r for r in rows if r["op"] == "scale_out" and r["base"]["units"] == f"feature:{top['j']}"][0]
        self.assertLess(r["dm"], 0)                       # shrinking the top feature lowers its margin
        self.assertTrue(r["in_range"])
        q = mc.apply(p, [r["cmd"]], 0)
        m1 = audit.scores(mc, q, [top], X)[top["key"]]
        self.assertLess(abs(m1), 0.6 * m0)                # first-order estimate moves most of the way to 0

    def test_table_is_deterministic_and_covers_ops(self):
        mc, p, X, audit, concl = _setup(seed=1)
        c = [c for c in concl if c["type"] == "order"][0]
        a = H.probe_table(mc, audit, c, p, p, X)[2]
        b = H.probe_table(mc, audit, c, p, p, X)[2]
        self.assertEqual([r["cmd"] for r in a], [r["cmd"] for r in b])
        self.assertTrue({"scale_out", "scale_in", "shift_in", "shift_unit", "shift_bias"} >= {r["op"] for r in a})

    def test_extra_text_for_prompt(self):
        mc, p, X, audit, concl = _setup(seed=2)
        c = concl[0]
        state = core.GenericState(mc, p, concl, 36, audit)
        text = H.target_pd(mc, audit, c, X)(state, [0])
        self.assertIn(c["key"], text)
        self.assertIn("probe responses", text)
        self.assertIn("margin", text)
        for r in H.probe_table(mc, audit, c, p, p, X)[2][:3]:
            mc.apply(p, [r["cmd"]], 0) if r["in_range"] else None   # suggested commands are valid programs


if __name__ == "__main__":
    unittest.main()
