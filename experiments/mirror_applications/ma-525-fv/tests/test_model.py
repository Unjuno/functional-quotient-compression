from bench import *
import unittest


class Test(unittest.TestCase):
    def test_clean(self):
        for m, c in codes(1).items():
            i, v = route(pack(m, np.eye(32), c), np.packbits(c, axis=1))
            torch.testing.assert_close(i % 4, torch.arange(32) % 4)

    def test_unique(self):
        self.assertEqual(len(np.unique(codes(1)["walsh16"], axis=0)), 32)

    def test_size(self):
        self.assertEqual(len(pack("mirror", np.eye(32), codes(1)["mirror"])), 4352)
