import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_fold(self):
        p = [b.rand(128, 32), b.rand(128, 32), b.rand(8, 32), b.rand(8, 32)]
        q = b.rand(8, 4, 32)
        torch.testing.assert_close(
            b.read(p, q, q, "mirror")[0], b.read(p, q, q, "fold")[0]
        )

    def test_index(self):
        q = b.rand(8, 4, 32)
        self.assertEqual(
            b.read([b.rand(128, 32)] * 2, q, q, "shared")[1].shape, (1, 4, 32)
        )

    def test_reload(self):
        k = b.rand(512, 32)
        torch.testing.assert_close(b.load(b.pack(k))[0], k)
