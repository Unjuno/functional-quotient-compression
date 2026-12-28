from angular import *
import unittest


class Test(unittest.TestCase):
    def test_zero(self):
        net = Field("view")
        x = t.randn(6, 3)
        t.testing.assert_close(net(x, t.zeros(1, 4)), net.y(net.h(x).tanh()) * 10)

    def test_bands(self):
        self.assertEqual(bands(load("e2a")[1]).shape, (9, 128))

    def test_geometry(self):
        a, b = split(1146)
        self.assertFalse(set(a) & set(b))
        self.assertTrue((coords(np.arange(9), 3)[:, 2] == 1).all())

    def test_channel(self):
        self.assertFalse(np.array_equal(load("ofc")[1], load("ofc", 3)[1]))
