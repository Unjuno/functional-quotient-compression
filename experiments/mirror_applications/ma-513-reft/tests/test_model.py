from bench import *
import unittest


class Test(unittest.TestCase):
    def test_ramp(self):
        torch.testing.assert_close(
            expand("mirror", torch.tensor([0.0, 3.0]), ()), torch.arange(4.0)
        )

    def test_interval(self):
        d = load(pack("interval", torch.ones(8, 24), torch.ones(1), (1, 3)))
        torch.testing.assert_close(d[0, :, 0], torch.tensor([0.0, 1.0, 1.0, 0.0]))

    def test_metric(self):
        x = torch.zeros((2, 8), dtype=torch.long)
        r = torch.randn(1, 2, 16).log_softmax(2)
        self.assertEqual(float(metrics(x, r, r.expand(8, -1, -1))[2]), 0)
