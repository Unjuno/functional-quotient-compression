import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_sign(self):
        self.assertTrue((b.signs(4) ** 2 == 1).all())

    def test_int8(self):
        t = b.rand(1024, 128)
        y = b.decode(b.encode(t, None, "int8"), "int8")
        self.assertLess(float((t - y).norm() / t.norm()), 0.01)

    def test_pca(self):
        t = b.rand(1024, 16) @ b.rand(16, 128)
        v = torch.linalg.svd(t, full_matrices=False).Vh[:16]
        y = b.decode(b.encode(t, v, "project"), "project")
        self.assertLess(float((t - y).norm() / t.norm()), 1e-5)
