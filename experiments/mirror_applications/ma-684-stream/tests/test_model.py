import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_isolate(self):
        p = [torch.zeros(4, 64, 8), torch.ones(8, 128)]
        b.write(p, 0, torch.ones(32, 128))
        self.assertEqual(b.read(p)[1:].sum(), 0)
        self.assertGreater(b.read(p)[0].sum(), 0)

    def test_leak(self):
        p = [torch.zeros(64, 8), torch.ones(8, 128)]
        b.write(p, 0, torch.ones(32, 128))
        self.assertGreater(b.read(p)[1].sum(), 0)

    def test_roundtrip(self):
        p = [b.rand(4, 64, 8), b.rand(8, 128)]
        torch.testing.assert_close(b.read(p), b.read(b.load(b.pack(*p))))
