from bench import *
import unittest


class Test(unittest.TestCase):
    d = torch.eye(24)[:16]
    a = d[:12]
    g = torch.ones(25)

    def test_gate(self):
        self.assertFalse(
            decode(pack("dense", self.d, self.a, self.g, 0), torch.zeros(1, 24))[
                1
            ].item()
        )

    def test_exact(self):
        x = torch.ones(1, 24)
        v, _ = decode(pack("mirror", self.d, self.a, self.g, 0), x)
        torch.testing.assert_close(v[:12, 0], x + self.a)

    def test_bytes(self):
        self.assertEqual(len(pack("mirror", self.d, self.a, self.g, 0)), 1700)
