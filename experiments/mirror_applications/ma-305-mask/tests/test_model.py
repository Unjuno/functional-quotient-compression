from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_rotate(self):
        z = np.eye(32, dtype="f")
        np.testing.assert_allclose(rotate(z, np.zeros(16))[0], z)

    def test_bytes(self):
        z = np.eye(32, dtype="f")
        self.assertEqual(
            [len(dump(m, z, z, z)) for m in ["mirror", "logit", "weight"]],
            [8384, 12416, 8320],
        )

    def test_agree(self):
        self.assertEqual(len(list(run(305000, "stress"))), 5)
