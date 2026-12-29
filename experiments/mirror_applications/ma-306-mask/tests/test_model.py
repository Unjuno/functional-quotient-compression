from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_inverse(self):
        a = signs(3, (8, 32, 32))
        for m in ["shift", "mirror"]:
            np.testing.assert_equal(bind(m, bind(m, a, 4), 4, True), a)

    def test_single(self):
        a = signs(3, (1, 32, 32)) > 0
        np.testing.assert_equal(
            load(dump("mirror", np.eye(32, dtype="f"), a, 4))[0](), a
        )

    def test_bytes(self):
        a = signs(3, (8, 32, 32)) > 0
        self.assertEqual(len(dump("mirror", np.eye(32, dtype="f"), a, 4)), 4352)
