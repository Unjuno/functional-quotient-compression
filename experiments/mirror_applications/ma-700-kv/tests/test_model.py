import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_fold(self):
        x = b.rand(2, 1, 32, 32)
        a = b.rand(2, 8, 16)
        q = b.rand(8, 4, 32)
        torch.testing.assert_close(
            b.read(b.encode(x, a, "mirror"), q), b.read(b.encode(x, a, "fold"), q)
        )

    def test_identity(self):
        x = b.rand(2, 1, 32, 32)
        a = torch.zeros(2, 8, 16)
        q = b.rand(8, 4, 32)
        torch.testing.assert_close(
            b.read(b.encode(x, a, "mirror"), q), b.read(b.encode(x, a, "after"), q)
        )

    def test_size(self):
        self.assertEqual(
            len(b.encode(b.rand(2, 1, 512, 32), b.rand(2, 8, 16), "mirror")), 21632
        )
