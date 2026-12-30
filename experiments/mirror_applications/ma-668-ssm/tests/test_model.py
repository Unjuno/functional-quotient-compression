import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_bank(self):
        r = b.bank()
        torch.testing.assert_close(r @ r.mT, torch.eye(64).expand_as(r))

    def test_bits(self):
        w = torch.randint(-7, 8, (32, 64)).float()
        w[:, 0] = 7
        torch.testing.assert_close(
            w, b.decode(b.encode(w, "plain", b.bank()), b.bank())[0]
        )

    def test_search(self):
        w = b.rand(32, 64)
        r = b.bank()

        def err(m):
            return (w - b.decode(b.encode(w, m, r), r)[0]).norm()

        self.assertLessEqual(err("mirror"), err("global"))
