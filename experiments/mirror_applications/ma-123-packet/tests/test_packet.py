from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_equivalence(self):
        rows = list(run(123000, "aligned"))
        self.assertAlmostEqual(rows[1]["nll"], rows[-1]["nll"])
        self.assertEqual(rows[-2]["valid"], 1)

    def test_private(self):
        self.assertLess(list(run(123000, "private"))[-2]["valid"], 0.5)

    def test_draw(self):
        p = np.eye(16, dtype="f")[ctx[:64] % 16]
        t = np.tile(x[::-1], (64, 1)).astype("u1")
        for m in ["mirror", "coupled"]:
            y, z = draw(*load(export(m, p, t)), np.random.default_rng(1))
            np.testing.assert_equal(z, 15 - y)
