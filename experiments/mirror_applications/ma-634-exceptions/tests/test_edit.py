from edit import *
import unittest


class Checks(unittest.TestCase):
    def test_fit(self):
        _, _, y = next(run(42))
        np.testing.assert_allclose(render(fit("ls", y)), y, atol=1e-10)

    def test_private(self):
        _, _, _, y = next(world(42))
        e = y - render(fit("robust", y))
        self.assertLessEqual(
            np.linalg.norm(y - render(fit("mirror2", y))), np.linalg.norm(e)
        )

    def test_hold(self):
        _, _, _, y = next(world(42))
        z = y.copy()
        z[H] += 1
        for m in ["ls", "robust", "relation2"]:
            np.testing.assert_array_equal(fit(m, y)["col"], fit(m, z)["col"])
