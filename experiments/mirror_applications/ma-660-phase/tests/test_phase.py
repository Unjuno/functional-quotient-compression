from phase import *
import unittest


class Checks(unittest.TestCase):
    def test_energy(self):
        x = stream(4, "mixed")[0]
        w = init("mirror") + 1
        np.testing.assert_allclose(
            np.linalg.norm(predict("mirror", w, x), axis=1),
            np.linalg.norm(x, axis=1),
            rtol=1e-6,
        )

    def test_state(self):
        for m in MODES:
            name, w, lr = restore(pack(m, init(m)[0]))
            self.assertEqual((name, lr), (m, 0.5))
            np.testing.assert_array_equal(w, init(m)[:1])

    def test_cross(self):
        x = stream(4, "aligned")[0]
        w = init("cross")
        y = predict("mirror", w + 0.7, x)
        update("cross", w, x, y, x, 0.5)
        np.testing.assert_allclose(predict("cross", w, x), y, atol=1e-6)
