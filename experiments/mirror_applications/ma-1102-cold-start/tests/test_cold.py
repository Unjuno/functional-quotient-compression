from cold import t, load_digits, split, Path, json, csv, decision
import unittest


class Test(unittest.TestCase):
    def test_split(self):
        y = t.tensor(load_digits(return_X_y=True)[1])
        for seed in [1102, 110201, 110202, 110203]:
            i, j = split(y, seed)
            assert sorted(t.cat([i, j]).tolist()) == t.where(y >= 6)[0].tolist()
            assert t.bincount(y[i])[6:].tolist() == [16] * 4

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 21 and {r["seed"] for r in a} == {110201, 110202, 110203}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert r["bytes"] == r["reusable"] + 4 * r["increment"]
            assert r["source_n"] + r["shots"] + r["test"] == 1797
            self.assertAlmostEqual(r["nll"], sum(json.loads(r["task_nll"])) / 4)

    def test_gate(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert decision([dict(r, accuracy=0.6) for r in a]) == "NOT ESTABLISHED"
