from globaltt import *
import unittest


class Model(unittest.TestCase):
    def test_tt(self):
        p = init("view", 5)
        p[4].normal_()
        y = decode("tt4", p[:5])
        for m in ["view", "gain"]:
            t.testing.assert_close(y, decode(m, p))
        for i in range(4):
            for j in range(2):
                for k in range(2):
                    h = p[0][i] @ p[1][j] @ p[2][k]
                    t.testing.assert_close(
                        y[i, j, k], (h @ p[3].flatten(1)).view(16, 4) @ p[4]
                    )

    def test_address(self):
        p = init("view", 5)
        p[4].normal_()
        a = decode("view", p)
        p[5][1, 0, 0] = 0.4
        b = decode("view", p)
        assert int((a != b).any(-1).any(-1).sum()) == 1

    def test_labels(self):
        y = t.arange(10)
        assert (y // 2 == t.arange(4)[:, None]).sum(0).tolist() == [1] * 8 + [0] * 2


class Table(unittest.TestCase):
    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {110401, 110402, 110403}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        assert len({r["bytes"] - r["adapter"] for r in a}) == 1
        for r in a:
            self.assertAlmostEqual(
                sum(json.loads(r["task_nll"])) / 4, r["nll"], places=5
            )
        assert decision([dict(r, accuracy=0.1) for r in a]) == "NOT ESTABLISHED"
