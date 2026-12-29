from memory import *
import unittest


class Test(unittest.TestCase):
    def test_rank(self):
        g = np.random.default_rng(146000)
        w = (np.arange(4)[:, None] * g.normal(size=64)).astype("f")
        _, a = load(export("mirror", np.ones((128, 64), "f"), w, g))
        np.testing.assert_allclose(a[1] @ a[2], w, atol=1e-6)

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(146000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
