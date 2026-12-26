"""Write the numeric tables directly from the frozen AM-02 artifacts."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
stats = json.loads((root / "runs/DECISION.json").read_text())["panels"]
audit = json.loads((root / "runs/AUDIT.json").read_text())
names = {"native":"Native DOFA","constant":"Constant","linear_nm":"Interpolation","rank_r":"Rank 8",
         "rank_equal":"Rank 11","ls_map":"Free map","mirror":"Orthogonal view",
         "private":"Rank 8 + three exceptions","rank_2r":"Rank 16","compiled":"Compiled C+D"}
rows = ["# AM-02 · Panel means and timing\n",
        "Each primary deployment includes two heads, the dispatch table and the common trunk. Each accuracy is the arithmetic mean of three runs. Macro F1 uses ten classes, with a zero for the missing class.\n"]
for k,p in stats.items():
    rows += [f"## Panel {k}\n", "| Generator | Total B | Source acc. | Pooled acc. | Matched acc. | Matched F1 | Filter error | Feature error |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,row in p["means"].items():
        error = audit["panels"][k]["methods"][m]["feature_relative"]
        vals = [row[q]["accuracy"] for q in ("source","pooled","matched")]
        vals.extend([row["matched"]["macro_f1"],row["kernel"],error])
        rows.append("| "+names[m]+" | "+format(row["bytes"]["matched"],",")+" | "+
                    " | ".join(format(x,".5f") for x in vals)+" |")
    rows += ["", "| Generator | Generation MACs | Median ms | p95 ms | Batch 16 ms | Batch p95 ms | Images/s |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for m,t in audit["panels"][k]["timing"].items():
        g,b = t["generator"],t["batch16"]
        cost = audit["panels"][k]["methods"][m]["generator_mac"]
        vals = [g["median_ms"],g["p95_ms"],b["median_ms"],b["p95_ms"],b["images_per_second"]]
        rows.append("| "+names[m]+" | "+format(cost,",")+" | "+" | ".join(format(x,".3f") for x in vals)+" |")
    rows.append("")
(root/"TABLES.md").write_text("\n".join(rows))
