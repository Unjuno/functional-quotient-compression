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

    def test_pair(self):
        x = t.randn(12, 8)
        p = init("mirror")
        a = t.zeros(4, 8).scatter(1, p[3].long(), p[2].normal_().squeeze(1))
        r = t.stack([a.cos(), a.sin(), -a.sin(), a.cos()], -1).reshape(4, -1, 2, 2)
        t.testing.assert_close(run("mirror", p, x)[0], run("pair", p[:2] + [r], x)[0])
