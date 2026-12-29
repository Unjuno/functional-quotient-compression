from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_aligned(self):
        r = list(run(140000, "aligned"))
        self.assertAlmostEqual(r[3]["retained"], r[-1]["retained"])
        self.assertAlmostEqual(r[-1]["retained"] + r[-1]["tv"], 1)

    def test_private(self):
        r = list(run(140000, "private"))
        self.assertLess(r[-1]["retained"], r[3]["retained"])

    def test_pack(self):
        w = np.random.default_rng(0).random((64, 16)).astype("f")
        t = np.tile(x[:, None], (1, 4)).astype("u1")
        args = load(export("packed", w, t))
        np.testing.assert_equal(indices(*args), np.argsort(-w, 1)[:, :4])
