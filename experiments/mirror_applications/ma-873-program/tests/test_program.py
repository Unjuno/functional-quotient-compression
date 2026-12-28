from program import *
import unittest


class Checks(unittest.TestCase):
    def test_hold(self):
        a, b, *_ = world(2)
        np.testing.assert_allclose(
            prepare("seen", a, b),
            np.stack(
                [table(a, b)[i, j] for i in range(8) for j in range(4) if i % 4 != j]
            ),
        )

    def test_reload(self):
        a, b, x, _ = world(1)
        ids = np.arange(32, dtype="u1")
        z = restore(pack("joint", [a, b], ids))(x)
        np.testing.assert_allclose(
            z, restore(pack("cart", [table(a, b)], ids))(x), atol=1e-5
        )

    def test_split(self):
        self.assertIsNone(prepare("mirror", None, None))
