from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_equivalence(self):
        rows = list(run(124000, "aligned"))
        self.assertGreater(rows[-1]["nll"], np.log(2))
        self.assertAlmostEqual(rows[-2]["nll"], rows[-1]["nll"])
        self.assertGreater(rows[3]["nll"], rows[-1]["nll"])

    def test_private(self):
        self.assertLess(list(run(124000, "private"))[-1]["valid"], 0.99)

    def test_draw(self):
        p = np.eye(16, dtype="f")[ctx[:64] % 16]
        t = np.stack([x, (x + 5) % 16]).astype("u1")
        for m in ["mirror", "two", "ptp", "ar"]:
            y, z = draw(*load(export(m, p, t)), np.random.default_rng(1))
            self.assertEqual(set((z - y) % 16), {0, 5})
