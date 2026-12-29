import unittest
from scan import *


class Test(unittest.TestCase):
    def test_round(self):
        g = np.random.default_rng(1)
        x = g.normal(size=(4, 8, 32))
        a = g.normal(size=(4, 1, 16))
        np.testing.assert_allclose(rotate(rotate(x, a), -a), x, atol=1e-10)

    def test_static(self):
        self.check(False)

    def test_selective(self):
        self.check(True)

    def check(self, dyn):
        d = {r["mode"]: r for r in run(7, "aligned", dyn)}
        for m in ("fold", "mirror"):
            self.assertLess(d[m]["nmse"], 1e-10)
            self.assertEqual(d[m]["state"] * 4, d["full"]["state"])
