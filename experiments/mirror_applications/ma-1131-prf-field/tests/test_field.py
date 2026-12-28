import unittest
from field import *


class Tests(unittest.TestCase):
    def test_anchor(self):
        a = camera(1)[anchor]
        np.testing.assert_allclose(decode("interp", [a])[anchor], a, atol=1e-10)

    def test_origin(self):
        k = np.zeros((1, 169))
        k[0, 84] = 1
        np.testing.assert_allclose(transfer(k), 1)

    def test_split(self):
        self.assertEqual(anchor.sum(), 9)
        self.assertEqual((~anchor).sum(), 16)

    def test_code(self):
        a = camera(1)
        x = fit("view", np.stack([a, camera(2)]), a[anchor])
        k, size, _ = codec("view", x)
        self.assertEqual(size, 19908)
        np.testing.assert_allclose(k.sum(1), 1)
