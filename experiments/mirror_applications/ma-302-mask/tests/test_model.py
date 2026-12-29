from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_exact(self):
        a = np.random.default_rng(0).normal(size=(32, 32)) > 0
        v = shift(np.tile(a, (16, 1, 1)), range(16))
        np.testing.assert_equal(
            load(dump("mirror", np.eye(32, dtype="f"), v, 1))[0](), v
        )

    def test_xor(self):
        self.assertEqual(len(list(run(302000, "stress"))), 5)

    def test_bytes(self):
        self.assertEqual(
            len(dump("packed", np.eye(32, dtype="f"), np.zeros((16, 32, 32), bool), 1)),
            6272,
        )
