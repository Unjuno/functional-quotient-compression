from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gain", "tt", "full"]],
            [1088, 1088, 2176, 8576],
        )

    def test_tt(self):
        f = Model("tt")
        ref = sum(
            t.kron(
                t.kron(
                    f.left[0, 1, :, i].reshape(2, 2).contiguous(),
                    f.mid[0, 1, i, :, j].reshape(2, 2).contiguous(),
                ),
                f.right[0, 1, j].reshape(4, 4),
            )
            for i in range(2)
            for j in range(2)
        )
        t.testing.assert_close(f.weights()[0, 1], ref)

    def test_tied(self):
        f = Model("mirror")
        x = t.randn(32, 16)
        self.assertTrue(t.equal(f(x)[0], f(x, 2)[0]))
