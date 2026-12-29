from memory import *
import unittest


class Test(unittest.TestCase):
    def test_repeated(self):
        k = np.zeros((4, 128, 64), "f")
        k[:, 42] = np.arange(4)[:, None]
        for m in ["mirror", "replay"]:
            np.testing.assert_equal(decode(*load(export(m, k, None))), k)

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(150000, "private"))
        self.assertEqual(r[-1]["recall"], r[0]["recall"])
