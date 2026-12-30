from bench import *
import unittest


class Test(unittest.TestCase):
    def go(self, m):
        g = np.random.default_rng(123)
        p = [g.normal(size=s) for s in [(8, 16, 16), (32, 128), (128, 32), (128, 4)]]
        return rollout(
            pack(m, [64], p), [1, 2, 1], np.ones((3, 32), "f"), np.ones((3, 16), "f")
        )

    def test_pack(self):
        np.testing.assert_array_equal(self.go("packed")[0], self.go("online")[0])

    def test_hit(self):
        self.assertEqual(self.go("mirror")[1], 1)

    def test_cost(self):
        self.assertEqual(self.go("mirror")[2], 2 * 8704)
