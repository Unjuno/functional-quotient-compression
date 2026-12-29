from memory import *
import unittest


class Test(unittest.TestCase):
    def test_rank(self):
        g = np.random.default_rng(145000)
        w = np.tile(np.eye(64, dtype="f"), (4, 1, 1))
        w[1:, :, :2] *= -1
        _, a = load(export("mirror", w[0], w, g))
        np.testing.assert_allclose(a[1] + a[2] @ a[3], w, atol=1e-6)

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(145000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
