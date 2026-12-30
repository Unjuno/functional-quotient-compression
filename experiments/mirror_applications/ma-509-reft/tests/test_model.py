from bench import *
import unittest


class Test(unittest.TestCase):
    h = torch.randn(32, 24)
    u, v = torch.eye(24)[:2]

    def pred(self, m):
        return steer(m, self.h, self.u, self.v, -0.25)

    def test_norm(self):
        torch.testing.assert_close(
            self.pred("rotation").norm(dim=1), self.h.norm(dim=1)
        )

    def test_match(self):
        for m in ["add", "shear"]:
            torch.testing.assert_close(
                (self.pred(m) - self.h).norm(dim=1),
                (self.pred("rotation") - self.h).norm(dim=1),
            )

    def test_gate(self):
        mask = self.h[:, 1] < 0
        torch.testing.assert_close(self.pred("gate")[mask], self.h[mask])
