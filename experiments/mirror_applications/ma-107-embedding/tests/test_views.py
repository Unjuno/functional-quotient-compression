from views import *
import unittest


class Check(unittest.TestCase):
    def test_replay(self):
        x = np.ones((128, 16), "f")
        np.testing.assert_equal(unpack(pack("tied", np.zeros((4, 128), "u1"), x))[1], x)

    def test_fit(self):
        x = np.random.default_rng(2).normal(size=(4, 128, 16)).astype("f")
        y = rotate(x, np.ones((4, 1, 8), "f"))
        np.testing.assert_allclose(rotate(x, *fit("mirror", x, y)), y, atol=2e-6)

    def test_private(self):
        r = list(world(107000, "private"))
        self.assertEqual(r[-2]["excess"], r[0]["excess"])
        self.assertAlmostEqual(r[-2]["seen"], 0)
