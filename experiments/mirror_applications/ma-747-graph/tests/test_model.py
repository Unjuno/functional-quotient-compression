import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_hidden(self):
        t = b.rand(24, 3072)
        p = b.encode(t, "mirror")
        t[16:, 1024:] += 9
        self.assertEqual(p, b.encode(t, "mirror"))

    def test_growth(self):
        t = b.rand(24, 3072)
        self.assertEqual(
            len(b.encode(t, "mirror")) - len(b.encode(t[:16], "mirror")), 96
        )

    def test_private(self):
        t = b.rand(24, 3072)
        torch.testing.assert_close(
            b.decode(b.load(b.encode(t, "private")), "private")[16:, :1024],
            t[16:, :1024],
        )
