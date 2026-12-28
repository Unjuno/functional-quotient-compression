from textgen import *
import unittest


class Test(unittest.TestCase):
    def test_split(self):
        a, b = partitions()
        assert len(a) == 35 and len(b) == 10 and not set(a) & set(b)
        assert parse(prompts(a + b), words).tolist() == [list(x) for x in a + b]
        assert all(tuple(sorted(((i + 3) % 10, (j + 3) % 10))) in b for i, j in b)

    def test_order(self):
        for m in ["view", "dense", "factor", "film", "direct"]:
            g = Gen(m)
            a = parse(prompts(partitions()[1]), words)
            t.testing.assert_close(g(a), g(a.flip(1)))

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {110901, 110902, 110903}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            self.assertAlmostEqual(
                sum(json.loads(r["task_nll"])) / 10, r["nll"], places=5
            )
        assert [r["sha256"] for r in a if r["method"] == "view"] == [
            r["sha256"] for r in a if r["method"] == "wrong"
        ]
