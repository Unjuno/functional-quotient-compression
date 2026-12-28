import unittest
from ensemble import mix, np, stdtrit, u


class Check(unittest.TestCase):
    def test_endpoints(self):
        z = stdtrit(4, u)
        for k, p in [(0.6, 1), (1.8, 0)]:
            np.testing.assert_allclose(mix(4, z, p), k * z, atol=5e-6)

    def test_order(self):
        self.assertTrue((np.diff(mix(5, stdtrit(5, u), 0.7)) > 0).all())

    def test_symmetry(self):
        q = mix(6, stdtrit(6, u), 0.3)
        np.testing.assert_allclose(q, -q[::-1], atol=5e-6)
