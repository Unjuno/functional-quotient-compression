from order import *
import unittest


class Checks(unittest.TestCase):
    def test_switch(self):
        a, b, y, x, n, _ = world(3, 1)
        f = restore(fit("mirror", a, b, y))
        for j in [0, -1]:
            np.testing.assert_allclose(
                f(np.full(16, 2 * j + 1) * -1, n[0]),
                (y[j] @ n[0, :, :, None])[:, :, 0],
                atol=1e-6,
            )

    def test_cached(self):
        a, b, y, x, n, _ = world(5, 4)
        np.testing.assert_allclose(
            *[rollout(restore(fit(m, a, b, y)), x, n) for m in ("cached", "mirror")],
            atol=2e-6,
        )

    def test_sizes(self):
        a, b, y, *_ = world(2, 1)
        self.assertEqual(len(fit("cached", a, b, y)), len(fit("mirror", a, b, y)))
