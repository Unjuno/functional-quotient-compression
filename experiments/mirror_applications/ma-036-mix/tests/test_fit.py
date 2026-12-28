import unittest
from dora import *


class Check(unittest.TestCase):
    def test_identity(self):
        w = t.randn(32, 32)
        for m in ["bank", "tie", "scalar", "independent", "hyper", "mirror"]:
            q = weight(m, w, init(m))
            t.testing.assert_close(q, w.expand_as(q))

    def test_geometry(self):
        w = t.randn(32, 32)
        z = apply(w, t.randn(32, 32 if direction else 1))
        if direction:
            t.testing.assert_close(w.norm(dim=1), z.norm(dim=1))
        else:
            t.testing.assert_close(
                t.nn.functional.normalize(w), t.nn.functional.normalize(z)
            )

    def test_replay(self):
        p = init("mirror")
        m, q = unpack(pack("mirror", p))
        for x, y in zip(p, q):
            self.assertTrue(t.equal(x, y))
