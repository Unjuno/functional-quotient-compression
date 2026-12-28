import unittest
from adaptive import ranks, encode, decode, Net, t, decompose


class Check(unittest.TestCase):
    def test_budget(self):
        a = ranks(t.randn(9, 16))
        self.assertEqual(sum(a), 18)
        self.assertLessEqual(max(a), 4)

    def test_roundtrip(self):
        n = Net("tie", 1)
        ds = [(t.eye(16), t.ones(16), t.eye(16))] * 9
        b = encode("mirror", n, ds, [2] * 9)
        q, p = decode(b)
        self.assertTrue(t.equal(q.a, n.a))
        self.assertTrue(
            t.equal(p[0][0] @ p[0][1], t.diag(t.tensor([1.0, 1.0] + [0.0] * 14)))
        )

    def test_weighted(self):
        x = t.randn(128, 16)
        u, s, v = decompose(x, x * 2, True)
        t.testing.assert_close((u * s) @ v, t.eye(16))
