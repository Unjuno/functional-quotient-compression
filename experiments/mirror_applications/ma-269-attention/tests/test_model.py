from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_identity(self):
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("tied")
        self.assertTrue(t.equal(a.weights(), b.weights()))

    def test_equivalent(self):
        f = Model("ia3")
        x = t.randn(16, 16)
        with t.no_grad():
            f.a.normal_()
        t.testing.assert_close(
            x @ f.weights()[1:], (x @ f.w[1:]) * (1 + f.a[:, :, None])
        )

    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "ia3", "full"]],
            [1920, 1920, 6272],
        )
