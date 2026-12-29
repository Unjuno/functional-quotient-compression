from memory import *
import unittest


class Test(unittest.TestCase):
    def test_wrap(self):
        g = np.random.default_rng(142000)
        k = g.normal(size=(128, 64)).astype("f")
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        t = np.tile((127 * np.arange(128) + 3) % 128, (4, 1)).astype("u1")
        for m in ["mirror", "lookup", "full"]:
            np.testing.assert_equal(
                retrieve(*load(export(m, k, t, g)), np.tile(k, (4, 1, 1))), t
            )

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(142000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
