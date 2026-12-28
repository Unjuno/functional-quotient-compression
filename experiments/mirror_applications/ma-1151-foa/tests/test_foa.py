from foa import room, paths, target, MODES, fit, pack, restore, np
import unittest


class Check(unittest.TestCase):
    def test_unit(self):
        u, h = paths(room(1)[0])
        np.testing.assert_allclose(np.linalg.norm(u[:, :, 1:], axis=2), 1)

    def test_phase(self):
        u, h = paths(room(2)[0])
        np.testing.assert_allclose(h[:, 1] / h[:, 0], h[:, 0] / abs(h[:, 0]))

    def test_payload(self):
        q, g = room(3)
        w = np.eye(16, 4).astype("<f4")
        for m in MODES:
            d = fit(m, w, q, target(q, g))
            if m in ("mirror", "packed"):
                self.assertEqual(len(d), 4)
            self.assertTrue(np.isfinite(restore(pack(m, w, [d]))(0, q)).all())
