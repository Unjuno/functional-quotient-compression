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


class Audit(unittest.TestCase):
    def test_groups(self):
        e, names, y, _, _ = dataset(False)
        names = [re.sub("^rel|[0-9]+$", "", s) for s in names]
        for seed in [111901, 111902, 111903]:
            for n, sets in enumerate(
                json.loads(Path(f"runs/{seed}.json").read_text()), 2
            ):
                assert len(sets) == len(set(tuple(sorted(s)) for s in sets)) == 192
                for s in sets:
                    assert len({names[i] for i in s}) == n
                    for i, j in itertools.combinations(s, 2):
                        assert 2 * (y[i] & y[j].T).sum() < min(y[i].sum(), y[j].sum())

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 36
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert r["test"] >= 64 and r["hits1"] <= r["mrr"] <= 1
            assert r["train"] == 311 * 196
