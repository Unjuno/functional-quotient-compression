import csv, unittest

with open("RESULTS_CORE.csv") as f:
    rows = list(csv.DictReader(f))


class Check(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(len({(r["seed"], r["mode"], r["window"]) for r in rows}), 120)

    def test_errors(self):
        self.assertEqual(sum(int(r["errors"]) for r in rows), 0)

    def test_accounting(self):
        for r in rows:
            if r["mode"] in ("0", "1"):
                self.assertEqual(int(r["bytes"]), 262168)
            if r["mode"] == "2":
                self.assertEqual(
                    int(r["bytes"]), 262168 + 8208 * (1 + int(r["window"]))
                )
