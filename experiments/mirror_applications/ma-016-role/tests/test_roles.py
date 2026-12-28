import unittest
from roles import t, Net, rot


class Check(unittest.TestCase):
    def test_norm(self):
        x = t.randn(12, 16)
        t.testing.assert_close(rot(x, t.randn(12)).norm(dim=1), x.norm(dim=1))

    def test_composition(self):
        x = t.randn(12, 16)
        a, b = t.randn(2, 12)
        t.testing.assert_close(rot(rot(x, a), b), rot(x, a + b))

    def test_tie(self):
        x, r, i = t.randn(12, 16), t.randn(12, 4), t.arange(12) % 3
        a = Net("tie", 4)(x, r, i, i)
        for m in ("angle", "mirror", "linear", "gate", "rank"):
            t.testing.assert_close(a, Net(m, 4)(x, r, i, i))
