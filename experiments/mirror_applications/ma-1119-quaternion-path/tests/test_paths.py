from paths import *
import unittest


class Model(unittest.TestCase):
    def test_mul(self):
        i, j, k = t.eye(4)[1:]
        assert t.equal(mul(i, j), k) and t.equal(mul(j, i), -k)

    def test_simple(self):
        y = t.zeros(3, 4, 4, dtype=t.bool)
        y[0, 0, 1] = y[1, 1, 0] = y[1, 1, 2] = y[2, 2, 3] = y[2, 2, 1] = True
        assert paths(y, (0, 1, 2)).nonzero().tolist() == [[0, 3]]

    def test_groups(self):
        for sets in json.loads(Path("runs/1119.json").read_text()):
            assert len(set(tuple(sorted(s)) for s in sets)) == 192
