from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_collisions(self):
        self.assertEqual(len(set(positions(np.tile(np.arange(8), (8, 1))).flat)), 64)

    def test_replay(self):
        idx = np.tile(np.arange(8), (4, 1))
        w = np.arange(512, dtype="f").reshape(4, 8, 16)
        x = np.ones((3, 1, 64), "f")
        np.testing.assert_equal(
            load(dump("scatter", idx, w, 1))(x), x[:, :, :8] @ w[:3]
        )

    def test_bytes(self):
        self.assertEqual(
            len(
                dump("mirror", np.arange(64).reshape(8, 8), np.ones((8, 8, 16), "f"), 1)
            ),
            1216,
        )
