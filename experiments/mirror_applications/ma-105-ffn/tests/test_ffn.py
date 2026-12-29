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

    def test_fold(self):
        x = t.randn(12, 8)
        p = init("mirror")
        p[4].normal_()
        r = (p[2] * p[4]) @ p[3]
        t.testing.assert_close(run("mirror", p, x)[0], run("untied", p[:2] + [r], x)[0])
