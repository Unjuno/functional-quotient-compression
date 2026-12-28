from tensor import *
import unittest


class Checks(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(D, 80)
        self.assertTrue(all(i.path_shape == (4, 1, 4) for i in TP.instructions))

    def test_zero(self):
        p = init("mirror")
        t.testing.assert_close(weights("mirror", p), p[0].expand(16, -1))

    def test_energy(self):
        p = init("mirror")
        p[1].normal_()
        t.testing.assert_close(weights("mirror", p).norm(dim=1), p[0].norm().expand(16))

    def test_fold(self):
        w = t.randn(D)
        a = t.randn(16, 2, 4, 4)
        x = t.randn(16, 5, 16)
        r = t.randn(16, 5, 3)
        scal = x[:, :, :4] @ a[:, 0]
        vec = t.einsum(
            "btic,bij->btjc", x[:, :, 4:].reshape(16, 5, 4, 3), a[:, 1]
        ).flatten(2)
        t.testing.assert_close(
            couple(t.cat([scal, vec], -1), r, w.expand(16, -1)),
            couple(x, r, mix(w, a)),
            atol=1e-5,
            rtol=1e-5,
        )
