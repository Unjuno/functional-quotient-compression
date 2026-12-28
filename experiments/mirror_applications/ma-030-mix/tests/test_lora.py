from lora import np, J, basis, fit, pack, decode
import unittest


class Check(unittest.TestCase):
    def test_J(self):
        np.testing.assert_equal(J(32) @ J(32), -np.eye(32))

    def test_angle(self):
        a = np.eye(4, 32)
        b = a.T
        y = np.tile(basis(a, b)[1], (8, 1, 1))
        for m in [
            "adaptive",
            "hyperadapt",
            "rank1",
            "rank2",
            "mirror",
            "free",
            "hyper",
            "bank",
        ]:
            _, d = decode(pack(m, np.eye(32), fit(m, a, b, y)))
            np.testing.assert_allclose(d, y, atol=1e-6)

    def test_bytes(self):
        self.assertEqual(
            len(
                pack(
                    "mirror",
                    np.eye(32),
                    [np.eye(4, 32), np.eye(32, 4), np.zeros((8, 1))],
                )
            ),
            5280,
        )
