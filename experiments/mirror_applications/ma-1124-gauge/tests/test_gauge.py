import unittest
from gauge import t, table, rotate, decision


class TestGauge(unittest.TestCase):
    def test_joint(self):
        e = t.randn(5, 16, dtype=t.double)
        for m, k in [("rotate", 8), ("complex", 16)]:
            r = t.randn(3, k, dtype=t.double)
            t.testing.assert_close(
                table(m, e, r),
                table(m, rotate(e, t.arange(8, dtype=t.double)), r),
                rtol=0,
                atol=1e-12,
            )

    def test_rank_gate(self):
        self.assertEqual(
            decision([dict(op="joint", shift=1, drift=0, rank_changes=1)]), "FAIL"
        )

    def test_control(self):
        self.assertEqual(decision([dict(op="shuffle", changed=0)]), "NOT ESTABLISHED")
