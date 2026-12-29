from views import *
import unittest


class Check(unittest.TestCase):
    def test_pack(self):
        for m in modes:
            b = pack(m, init(m))
            self.assertEqual(pack(*unpack(b)), b)

    def test_identity(self):
        for m in modes:
            q = init(m)
            t.testing.assert_close(
                run(m, q), run("tied", [q[0][0] if m == "private" else q[0], q[1]])
            )

    def test_counts(self):
        t.testing.assert_close(data(115000).sum((-1, -2)), t.ones(2, 3))
