from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_identity(self):
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("tied")
        self.assertTrue(t.equal(a.weights(), b.weights()))

    def test_batch(self):
        f = Model("batch")
        with t.no_grad():
            f.a.normal_()
        self.assertTrue(
            t.allclose(
                f.weights(), f.w * (1 + f.a[..., :16, None]) * (1 + f.a[..., None, 16:])
            )
        )

    def test_bytes(self):
        self.assertEqual(len(Model("gain").dump()), len(Model("mirror").dump()))
