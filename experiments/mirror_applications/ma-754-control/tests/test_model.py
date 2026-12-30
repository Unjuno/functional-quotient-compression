import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_text(self):
        p = [b.rand(2, 32, 32), b.rand(16, 2048)]
        x, v, q = b.rand(16, 12, 32), b.rand(16, 8, 32), b.rand(16, 64, 32)
        torch.testing.assert_close(
            b.read(p, x, v, q, "full")[0], b.read(p, x, -v, q, "full")[0]
        )

    def test_zero(self):
        p = [b.rand(2, 32, 32), torch.zeros(16, 2048)]
        self.assertEqual(
            b.read(
                p, b.rand(16, 12, 32), b.rand(16, 8, 32), b.rand(16, 64, 32), "mirror"
            )[1].norm(),
            0,
        )

    def test_reload(self):
        t = b.rand(16, 2048)
        torch.testing.assert_close(b.decode(b.load(b.pack(t))), t)
