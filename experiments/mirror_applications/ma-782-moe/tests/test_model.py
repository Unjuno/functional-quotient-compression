import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_axis(self):
        w = (b.rand(12, 4) @ b.rand(4, 512)).view(12, 32, 16)
        torch.testing.assert_close(
            b.decode(b.load(b.encode(w, "mirror")), "mirror"), w, atol=3e-5, rtol=1e-5
        )

    def test_input(self):
        w = (b.rand(32, 4) @ b.rand(4, 192)).view(32, 12, 16).transpose(0, 1)
        torch.testing.assert_close(
            b.decode(b.load(b.encode(w, "input")), "input"), w, atol=3e-5, rtol=1e-5
        )

    def test_shared(self):
        w = b.rand(1, 32, 16).expand(12, -1, -1)
        torch.testing.assert_close(b.decode(b.load(b.encode(w, "gain")), "gain"), w)
