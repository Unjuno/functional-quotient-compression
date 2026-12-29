import unittest
from scan import *


class Test(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((4, 4, 32, 32), "f")

    def f(self, m):
        return load(export(m))[0](self.x)

    def test_basis(self):
        np.testing.assert_allclose(self.f("basis")[0], self.f("mirror")[0])

    def test_state(self):
        self.assertEqual(self.f("full")[1].size, 4 * self.f("mirror")[1].size)

    def test_endpoints(self):
        np.testing.assert_allclose(
            self.f("mirror")[0][0, [0, 3], 0, 0], [0.7, 0.03], atol=1e-6
        )
