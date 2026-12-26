"""Metadata and offline viewer checks. No network access or trained models needed."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import build
import verify


class MapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build.assemble()
        cls.by_id = {r["id"]:r for r in cls.data["entries"]}

    def test_multiple_protocols_count_one_candidate(self):
        self.assertEqual(len(self.by_id),sum(self.data["registry"].values()))
        for ident in ("MA-526","MA-533","MA-534","MA-546"):
            self.assertGreaterEqual(len(self.by_id[ident]["variants"]),2)
        self.assertEqual([v["status"] for v in self.by_id["MA-526"]["variants"][:2]],["SCREENING","FAIL"])
        self.assertEqual(self.by_id["MA-526"]["status"],"FAIL")

    def test_fallback_does_not_promote_rotation(self):
        row = self.by_id["MA-1072"]
        self.assertEqual(row["status"],"FAIL")
        self.assertEqual(row["variants"][1]["scope"],"follow_up")
        self.assertEqual(row["variants"][1]["status"],"PROMISING")

    def test_feasibility_is_separate_from_results(self):
        for ident in ("MA-898","MA-1066"):
            v = self.by_id[ident]["variants"][0]
            self.assertEqual(v["scope"],"feasibility")
            self.assertIn("Verification",v["note"])
        self.assertEqual(self.by_id["MA-594"]["variants"][0]["scope"],"disposition")

    def test_partial_and_repaired_paths(self):
        self.assertIn("RESULTS.md",self.by_id["MA-1058"]["variants"][0]["files"]["report"][1])
        v = self.by_id["MA-640"]["variants"][0]
        self.assertNotEqual(v["files"]["protocol"][0],v["revision"])
        self.assertNotIn("table",self.by_id["MA-594"]["variants"][0]["files"])
        self.assertIn("runs/RESULTS_CORE.csv",self.by_id["MA-436"]["variants"][0]["files"]["table"][1])

    def test_invalid_pin_rejected(self):
        r = verify.read(verify.ROOT/"PINS.csv")[0]
        for change in (dict(revision="main"),dict(report="../README.md"),dict(table_blob="0"*39),
                       dict(folder="experiments/mirror_applications/ma-99999-unrelated")):
            with self.assertRaises(AssertionError):
                list(verify.validate(dict(r,**change)))

    def test_checked_viewer_is_reproducible_and_no_external_scripts(self):
        html = build.render()
        self.assertEqual(html,(verify.ROOT/"MAP.html").read_text())
        data = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(json.loads(data)["registry"],self.data["registry"])
        self.assertNotIn("<",data)
        self.assertNotIn("<script src=",html)
        self.assertNotIn("innerHTML",html)

    def test_all_submitted_records_have_reports(self):
        for r in self.by_id.values():
            if r["status"]!="UNTESTED":
                self.assertTrue(r["claim"])
                self.assertTrue(r["variants"])
            for v in r["variants"]:
                self.assertTrue({"report","protocol","verification"}<=v["files"].keys())
                self.assertEqual(len(v["revision"]),40)


if __name__=="__main__":
    unittest.main()
