import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_tie(self):
        _, a = b.read([torch.ones(2, 1), torch.eye(2)], torch.ones(2, 1), "full")
        torch.testing.assert_close(a, torch.full((2, 2), 0.5))

    def test_write(self):
        p = b.load(
            b.write(
                torch.eye(2), torch.eye(2), torch.eye(2), torch.ones(1, 2), "mirror"
            )
        )
        torch.testing.assert_close(p[1], torch.tensor([[1.0, 1.0], [0.0, 1.0]]))

    def test_oracle(self):
        _, a = b.read(
            [torch.ones(2, 1), torch.eye(2), torch.eye(2)], torch.ones(2, 1), "oracle"
        )
        torch.testing.assert_close(a, torch.eye(2))
