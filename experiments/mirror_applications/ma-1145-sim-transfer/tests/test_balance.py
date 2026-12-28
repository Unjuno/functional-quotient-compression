from balance import *
import unittest


class Test(unittest.TestCase):
    def test_gravity_inertia(self):
        for p in train:
            m = model(p)
            d = mj.MjData(m)
            d.qpos[0] = 0.25
            d.qvel[0] = 0.5
            d.qfrc_applied[0] = 1.0
            mj.mj_forward(m, d)
            g, I, b = physics(p[None])
            self.assertAlmostEqual(
                d.qacc[0], float((g * np.sin(0.25) + 1 - 0.5 * b) / I), places=6
            )

    def test_history(self):
        self.assertEqual(Net("view")(t.zeros(8, 8, 3)).shape, (8, 2))

    def test_size(self):
        self.assertLess(codec(Net("view"))[1], codec(Net("id"))[1])

    def test_training(self):
        x, y = samples()
        self.assertTrue((y.bincount() == 512).all())
        self.assertTrue(t.isfinite(x).all())
