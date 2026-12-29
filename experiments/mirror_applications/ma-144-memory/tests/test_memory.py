from memory import *
import unittest


class Test(unittest.TestCase):
    def test_align(self):
        k = np.random.default_rng(144000).normal(size=(128, 64)).astype("f")
        np.testing.assert_equal(
            align(np.stack([k, -k[:, ::-1]]), *fit(np.stack([k, -k[:, ::-1]]))),
            np.stack([k, k]),
        )

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(144000, "private"))
        self.assertGreater(r[-1]["changed_recall"], r[-2]["changed_recall"])
