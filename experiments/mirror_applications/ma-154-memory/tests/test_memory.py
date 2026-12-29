from memory import *
import unittest


class Test(unittest.TestCase):
    def test_gate(self):
        g = np.random.default_rng(154000)
        w = np.tile(np.eye(64, dtype="f"), (4, 1, 1))
        w[1:] *= g.normal(size=(3, 1, 64))
        _, a = load(export("mirror", w[0], w, g))
        np.testing.assert_allclose(a[1] * a[2][:, None], w)

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(154000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
