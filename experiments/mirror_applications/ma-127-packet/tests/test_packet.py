from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_entropy(self):
        r = list(run(127000, "aligned"))
        self.assertAlmostEqual(r[0]["nll"], r[-1]["nll"])
        self.assertLess(r[-1]["tv"], 1e-6)

    def test_private(self):
        self.assertGreater(list(run(127000, "private"))[-1]["tv"], 0.01)

    def test_uniform(self):
        p = np.ones((64, 16), "f") / 16
        w = np.ones((64, 4), "f") / 4
        o = np.arange(4, dtype="u1")
        for m in ["ar", "mirror", "hard", "ptp"]:
            args = load(export(m, p, w, o))
            j = law(*args)
            self.assertAlmostEqual(
                -(j[j > 0] * np.log(j[j > 0])).sum() / 64, np.log(64)
            )
            y, z = draw(*args, np.random.default_rng(2))
            self.assertTrue(np.all((z - y) % 16 < 4))
