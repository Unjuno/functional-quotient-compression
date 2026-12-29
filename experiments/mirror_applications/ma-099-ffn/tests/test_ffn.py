from ffn import *
import unittest


class Check(unittest.TestCase):
    def test_pack(self):
        for m in modes:
            b = pack(m, init(m))
            self.assertEqual(pack(*unpack(b)), b)

    def test_identity(self):
        x = t.randn(10, 8)
        for m in modes[2:]:
            p = init(m)
            t.testing.assert_close(run(m, p, x)[0], run("tied", p, x)[0])

    def test_dense(self):
        x = t.randn(12, 8)
        p = init("mirror")
        r = rotate(t.eye(16)[None], p[2].normal_())
        b = t.stack([r[:, i : i + 4, i : i + 4] for i in range(0, 16, 4)], 1)
        t.testing.assert_close(run("mirror", p, x)[0], run("dense", p[:2] + [b], x)[0])
