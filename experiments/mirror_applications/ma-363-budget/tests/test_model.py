from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.x = t.randn(16, 16)
        self.p = [t.randn(16, 32), t.randn(32, 16), t.randn(16), t.randn(2)]

    def test_size(self):
        self.assertEqual(len(pack("mirror", *self.p)), 4296)

    def test_skip(self):
        mask = select(self.x @ self.p[2])
        self.assertEqual(int(mask.sum()), 8)
        t.testing.assert_close(forward(self.x, "mirror", *self.p)[~mask], self.x[~mask])

    def test_dense(self):
        mask = select(self.x @ self.p[2])
        t.testing.assert_close(
            forward(self.x, "mirror", *self.p)[mask],
            forward(self.x, "dense", *self.p)[mask],
        )
