from memory import *
import unittest


class Test(unittest.TestCase):
    def test_inverse(self):
        g = np.random.default_rng(141000)
        k = g.normal(size=(1, 128, 64)).astype("f")
        y = rotate(k, g.normal(size=(4, 32)).astype("f"))
        np.testing.assert_allclose(
            rotate(y, -fit(y)), np.broadcast_to(y[0], y.shape), atol=2e-6
        )

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(141000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
