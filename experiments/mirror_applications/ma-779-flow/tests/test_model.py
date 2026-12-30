import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_reverse(self):
        x = b.rand(8, 32)
        w = b.rand(2, 16, 16) / 4
        g = torch.ones(2)
        torch.testing.assert_close(b.switch(b.switch(x, w, g), w, g, True), x)

    def test_order(self):
        x = torch.ones(8, 32)
        w = torch.eye(16).repeat(2, 1, 1)
        g = torch.ones(2)
        self.assertFalse(
            torch.allclose(b.switch(b.switch(x, w, g), w, g, True, True), x)
        )

    def test_size(self):
        self.assertEqual(len(b.pack(b.rand(2, 16, 16), b.rand(24, 2))), 2368)
