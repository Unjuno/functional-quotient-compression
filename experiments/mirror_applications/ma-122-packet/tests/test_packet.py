from packet import *
import unittest


class Test(unittest.TestCase):
    def test_shift(self):
        p = np.ones((64, 16), dtype="f") / 16
        t = np.tile((x + 5) % 16, (64, 1)).astype("u1")
        for m in ["ar", "mirror", "ptp", "joint"]:
            args = load(export(m, p, t))
            y, z = draw(*args, np.random.default_rng(3))
            np.testing.assert_equal(z, (y + 5) % 16)
            np.testing.assert_equal(law(*args), np.eye(16)[t] / 16)

    def test_private(self):
        r = list(run(122000, "private"))
        self.assertLess(r[-1]["valid"], 0.5)

    def test_mtp(self):
        r = list(run(122000, "aligned"))
        self.assertLess(r[1]["valid"], 0.5)
