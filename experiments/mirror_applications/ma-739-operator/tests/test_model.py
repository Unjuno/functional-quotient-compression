import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_bank(self):
        h = b.bank()
        torch.testing.assert_close(h.mT @ h, torch.eye(32).expand_as(h))

    def test_pack(self):
        w = torch.randint(-7, 8, (8, 16, 32, 16)).float()
        w[:, :, 0] = 7
        torch.testing.assert_close(
            b.decode(b.encode(w, b.bank(), 0, 4, "plain"), b.bank()), w
        )

    def test_cost(self):
        w = b.rand(8, 16, 32, 16)
        self.assertEqual(
            len(b.encode(w, b.bank(), torch.zeros(16, dtype=torch.long), 4, "mirror")),
            41104,
        )
