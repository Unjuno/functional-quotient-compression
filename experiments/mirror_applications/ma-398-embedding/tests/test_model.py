from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            len(pack("mirror", t.zeros(16, 8), t.zeros(8, 16), t.arange(256) % 16)),
            1408,
        )

    def test_cluster(self):
        x = t.eye(16).repeat(16, 1)
        j = cluster(x)
        t.testing.assert_close(means(x, j)[j], x)

    def test_mapping(self):
        j = t.randperm(256) % 16
        t.testing.assert_close(
            load(pack("mirror", t.zeros(16, 8), t.zeros(8, 16), j))[2], j
        )
