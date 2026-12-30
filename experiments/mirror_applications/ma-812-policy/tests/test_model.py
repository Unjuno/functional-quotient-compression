import unittest, bench as b, torch


class Check(unittest.TestCase):
    def setUp(self):
        self.p = [
            torch.linalg.qr(b.rand(32, 6)).Q,
            0.1 * b.rand(16, 6, 6),
            0.1 * b.rand(16, 6),
            torch.randint(16, (4, 4)),
        ]
        self.x = b.rand(4, 8, 32)

    def test_order(self):
        for m in ["dense", "mirror"]:
            torch.testing.assert_close(
                b.apply(self.x, self.p, b.compile_options(self.p, m), m, False),
                b.apply(self.x, self.p, [], "full", False),
            )

    def test_zero(self):
        self.p[1].zero_()
        self.p[2].zero_()
        torch.testing.assert_close(b.apply(self.x, self.p, [], "full", False), self.x)

    def test_state(self):
        self.assertEqual(len(b.pack(*b.compile_options(self.p, "mirror"))), 800)
