from local import *
import unittest


class Test(unittest.TestCase):
    def test_tiles(self):
        a = t.rand(1, 32, 32, 3)
        self.assertTrue(t.equal(tiles(a)[0, 1], a[0, :8, 8:16].reshape(64, 3)))

    def test_position(self):
        a = t.zeros(1, 16, 64, 3)
        a[:, 11] = 1
        self.assertEqual(Local("view").encode(a)[1].item(), 11)

    def test_packet(self):
        with t.no_grad():
            for m, size in [
                ("full", 768),
                ("global", 48),
                ("view", 177),
                ("rank2", 128),
            ]:
                self.assertEqual(packet(Local(m).encode(t.rand(1, 16, 64, 3))), size)
