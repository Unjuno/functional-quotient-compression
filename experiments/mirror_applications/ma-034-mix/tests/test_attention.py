import unittest
from attention import *


class Check(unittest.TestCase):
    def test_rotation(self):
        x = t.randn(1, 4, 16)
        z = views("mirror", [x, t.randn(8, 1, 1)])
        t.testing.assert_close(z.norm(dim=-1), x.norm(dim=-1).expand(8, -1))

    def test_replay(self):
        for m in ["bank", "tie", "gate", "lora", "hyper", "free", "mirror"]:
            p = init(m, t.randn(1, 4, 16))
            self.assertTrue(t.equal(views(m, p), views(*unpack(pack(m, p)))))

    def test_uniform(self):
        n = 4 if prompt else 8
        y = attend(
            t.zeros(8, n, 16),
            t.zeros(16, 32),
            (t.zeros(8, 1, 16), t.zeros(8, 4, 16), t.ones(8, 4, 16)),
        )
        t.testing.assert_close(y, t.full_like(y, 0.5))
