import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_reset(self):
        p = b.load(b.build(b.rand(1024), b.rand(24, 1024), "mirror"))
        for sign in (1, -1):
            b.toggle(p, "mirror", 3, sign)
        self.assertTrue(torch.equal(b.materialize(p, "mirror"), p[0]))

    def test_delta(self):
        p = b.load(b.build(b.rand(1024), b.rand(24, 1024), "full"))
        b.toggle(p, "full", 3, 1)
        torch.testing.assert_close(b.materialize(p, "full"), p[0] + p[2][3])

    def test_rank(self):
        d = b.rand(24, 4) @ b.rand(4, 1024)
        p = b.load(b.build(b.rand(1024), d, "mirror"))
        torch.testing.assert_close(p[2] @ p[3], d, atol=2e-5, rtol=1e-5)
