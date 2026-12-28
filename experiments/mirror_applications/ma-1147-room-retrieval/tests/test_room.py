from room import *
import unittest


class Test(unittest.TestCase):
    def test_holdout(self):
        for seed in range(10):
            a, b = split(seed)
            self.assertEqual(len(set(a) | set(b)), 9)

    def test_zero(self):
        a, x = load("e2a")
        self.assertEqual(metrics(x, x)["lsd"], 0)

    def test_bytes(self):
        a, x = load("e2a")
        j, k = split(0)
        state = fit("view", a, x[None], a[j], x[j])
        _, out, size, bank, _ = codec("view", state)
        self.assertEqual(size - bank - 256, 389)

    def test_nearest(self):
        self.assertEqual(nearest(np.array([0, 10], "u2"), np.array([9], "u2"))[0], 1)
