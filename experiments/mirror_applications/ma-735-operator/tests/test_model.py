import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_grid(self):
        torch.testing.assert_close(b.resample(b.grid(16)[None], True)[0], torch.eye(16))

    def test_projection(self):
        x = b.grid(16)
        torch.testing.assert_close(
            b.basis(x).T @ b.project(x), torch.eye(8) * 8 / 8.001
        )

    def test_permute(self):
        x = b.grid(12)
        torch.testing.assert_close(b.project(x.flip(0)), b.project(x).flip(0))
