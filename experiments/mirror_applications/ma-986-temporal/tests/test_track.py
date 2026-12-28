import unittest
import track as s
import numpy as np


class Test(unittest.TestCase):
    def test_prefix(self):
        a, x, r = s.tracks(986, 16)
        np.testing.assert_equal(
            s.history(x, r)[:, :40], s.history(x[:, :40], r[:, :40])
        )
        self.assertFalse(s.history(x, r)[r].any())

    def test_wrap(self):
        j, b = s.send("last", None, None, np.array([[63, 1, 28, 25]]))
        np.testing.assert_equal(b, [[3, 3, 9, 3]])

    def test_feedback(self):
        a, x, r = s.tracks(986, 2)
        p = np.ones(97, "f")
        j, b = s.send("mirror", p, s.history(x, r), x)
        np.testing.assert_equal(j, s.send("neural", p, s.history(x, r), x)[0])
