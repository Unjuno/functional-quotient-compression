import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_no_write(self):
        raw, n, _ = b.process([(1, torch.zeros(128))], None, "full")
        self.assertEqual(n, 0)
        self.assertEqual(b.read(b.load(raw)).sum(), 0)

    def test_repeated(self):
        self.assertEqual(b.process([(1, torch.ones(128))] * 2, None, "full")[1], 1)

    def test_replace(self):
        raw, n, _ = b.process(
            [(1, torch.ones(128)), (1, torch.zeros(128))], torch.eye(128), "mirror"
        )
        self.assertEqual(n, 2)
        self.assertEqual(b.read(b.load(raw)).sum(), 0)
