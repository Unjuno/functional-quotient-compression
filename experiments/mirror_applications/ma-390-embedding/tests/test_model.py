from bench import *
import unittest


class Test(unittest.TestCase):
    def test_degrees(self):
        self.assertEqual(
            t.bincount(buckets()).tolist(), [1] * 16 + [2] * 16 + [4] * 16 + [8] * 16
        )

    def test_norm(self):
        x = t.randn(240, 16)
        t.testing.assert_close(x.norm(dim=1), rotate(x, t.randn(240, 2)).norm(dim=1))

    def test_payload(self):
        self.assertEqual(
            [
                len(Model(m, t.eye(16)).dump())
                for m in ["mirror", "gain", "hash", "full"]
            ],
            [7168] * 3 + [16512],
        )
