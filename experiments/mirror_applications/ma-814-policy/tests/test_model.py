import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_reset(self):
        x = b.rand(64, 16)
        torch.testing.assert_close(
            b.policy(x, torch.zeros(64, 4), b.rand(4, 16, 16), "mirror"), x
        )

    def test_oracle(self):
        w = b.rand(64, 16, 16)
        loss, _ = b.rollout(b.rand(33, 64, 16), w, torch.empty(0), -w, "oracle")
        self.assertLess(loss.max(), 1e-10)

    def test_state(self):
        self.assertEqual(len(b.pack(b.rand(64, 4))), 1152)
