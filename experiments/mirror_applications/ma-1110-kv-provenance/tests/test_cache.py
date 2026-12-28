from cache import *
import unittest


class Test(unittest.TestCase):
    def test_reference(self):
        model, ids, queries = world(1110)
        for i in range(4):
            token = queries[i, 0]
            expected = pre(model, np.append(ids, token), i)[1][-1, -1] @ model["head"]
            for m in ["native", "hybrid"]:
                np.testing.assert_allclose(
                    forward(model, build(model, ids, m), m, i, token),
                    expected,
                    atol=1e-10,
                )

    def test_identity(self):
        model, ids, _ = world(1110)
        model["f"][:, 0] = 0
        for m in ["latent", "view"]:
            for i in range(4):
                np.testing.assert_allclose(
                    forward(model, build(model, ids, m), m, i, 7),
                    forward(model, build(model, ids, "native"), "native", i, 7),
                    atol=1e-10,
                )
