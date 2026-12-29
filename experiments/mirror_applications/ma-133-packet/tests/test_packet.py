from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_aligned(self):
        r = list(run(133000, "aligned"))
        self.assertAlmostEqual(r[0]["nll"], r[-1]["nll"])
        self.assertAlmostEqual(r[-1]["tv"], 0)

    def test_private(self):
        self.assertGreater(list(run(133000, "private"))[-1]["tv"], 0.1)

    def test_uniform(self):
        w = np.ones((64, 4), "f") / 4
        t = ((np.arange(4)[:, None] + np.arange(4) + 14) % 16).astype("u1")
        for m in ["ar", "mirror", "branch", "packet", "ptp", "mtp"]:
            args = load(export(m, w, t))
            np.testing.assert_allclose(mass(*args, t), 1 / 256 if m == "mtp" else 0.25)
            if m != "mtp":
                y = draw(*args, np.random.default_rng(2))
                self.assertTrue((np.diff(y.astype(int), axis=1) % 16 == 1).all())
