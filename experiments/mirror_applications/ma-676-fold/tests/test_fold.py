from fold import *
import unittest


class Checks(unittest.TestCase):
    def test_fold(self):
        x = data(2)[0]
        p = init("mirror")
        v = x @ p[0] - p[3][:, None]
        t.testing.assert_close(
            hidden("mirror", p, x), (v.relu() + (-v).relu()) * p[2][:, None]
        )

    def test_storage(self):
        x = data(3)[0]
        p = compact("mirror", init("mirror"), x)
        self.assertEqual(len(pack("mirror", p)), 1539)

    def test_reload(self):
        for m in MODES:
            x = data(3)[0]
            p = compact(m, init(m), x)
            t.testing.assert_close(predict(m, p, x), predict(*restore(pack(m, p)), x))
