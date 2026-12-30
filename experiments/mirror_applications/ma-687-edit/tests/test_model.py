import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_defer(self):
        k = torch.eye(2)
        self.assertEqual(b.read([k, k, k], -k, "mirror").norm(), 0)

    def test_recall(self):
        k = torch.eye(2)
        torch.testing.assert_close(b.read([k, k, k], k, "mirror"), k)

    def test_collision(self):
        k = torch.ones(2, 1)
        torch.testing.assert_close(
            b.read([k, torch.eye(2), torch.eye(2)], k, "mirror"),
            torch.full((2, 2), 0.5),
        )
