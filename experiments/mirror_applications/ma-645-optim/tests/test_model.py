import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_wrap(self):
        self.assertEqual(b.select(torch.eye(12), 11).argmax(0).tolist(), [11, 0, 1, 2])

    def test_null(self):
        q = torch.eye(8)[:, :4]
        self.assertEqual(b.update(q * 0, torch.eye(8)[:, 4:], q).abs().sum(), 0)

    def test_file(self):
        q = b.rand(48, 12)
        self.assertTrue(torch.equal(q, b.load(b.pack(q))[0]))
