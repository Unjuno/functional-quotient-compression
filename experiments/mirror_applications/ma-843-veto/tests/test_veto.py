from veto import *
import unittest


class Checks(unittest.TestCase):
    def test_cycle(self):
        k, *_ = world(1)
        f = restore(pack("mirror", k))
        np.testing.assert_allclose(f(k, 10), k @ k.T, atol=1e-6)

    def test_disable(self):
        k, *_ = world(2)
        for m in MODES:
            np.testing.assert_array_equal(restore(pack(m, k, False))(k), k @ k.T)

    def test_targets(self):
        k, *_ = world(3)
        for m in ["memit", "rome", "fisher"]:
            np.testing.assert_allclose(
                restore(pack(m, k))(k)[:8, :8]
                if m == "rome"
                else np.diag(restore(pack(m, k))(k)[:8, :8]),
                0,
                atol=1e-5,
            )
