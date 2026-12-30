import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_size(self):
        rows = list(b.run(682000, "aligned"))
        self.assertEqual(len(set(r["model"] for r in rows[:-1])), 1)

    def test_full(self):
        r = list(b.run(682000, "stress"))[-1]
        self.assertEqual(r["leak"] + r["error"], 0)

    def test_sparse(self):
        p = b.load(
            b.allocate("mirror", torch.zeros(8, 64), torch.ones(64), torch.ones(8, 64))
        )
        self.assertEqual((b.decode(p) == 0).sum(), 48)
