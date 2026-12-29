from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_grid(self):
        c = np.eye(32, dtype="f")[[8 * j + i for i in range(4) for j in range(4)]]
        b = dump("mirror", c, np.zeros((16, 8), "u1"), np.ones((16, 8, 8), "f"))
        np.testing.assert_equal(load(b)(c)[0], np.arange(16))

    def test_bytes(self):
        b = dump(
            "mirror",
            np.zeros((16, 32), "f"),
            np.zeros((16, 8), "u1"),
            np.ones((16, 8, 8), "f"),
        )
        self.assertEqual(len(b), 4880)

    def test_rank(self):
        self.assertEqual(len(list(run(300000, "stress"))), 5)
