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

    def test_full(self):
        x = t.randn(12, 8)
        p = init("mirror")
        a = p[2].normal_() + p[3].normal_()
        assert t.equal(run("mirror", p, x)[0], run("full", p[:2] + [a], x)[0])
