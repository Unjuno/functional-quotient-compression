from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_orthogonal(self):
        f = Model("mirror")
        with t.no_grad():
            f.a.normal_()
        w = f.weights()
        t.testing.assert_close(w @ w.mT, (f.w @ f.w.mT).expand(3, 4, 16, 16))

    def test_gqa(self):
        w = Model("gqa").weights()
        self.assertTrue(t.equal(w[1:, 0], w[1:, 1]))
        self.assertFalse(t.equal(w[1:, 0], w[1:, 2]))

    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gqa", "full"]],
            [2240, 4224, 6272],
        )
