"""Derivative tables for the paired-location screen."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
a=json.loads((root/"runs"/"AUDIT.json").read_text())
d=json.loads((root/"runs"/"DECISION.json").read_text())
labels={"native":"Native","rank8":"Rank 8","rank8_dc":"Rank 8 + mean","rank8_ac":"Rank 8 + checkerboard",
        "rank9":"Rank 9","rank11":"Rank 11","mirror":"Orthogonal","mirror_dc":"Orthogonal + mean",
        "free":"Free map","free_dc":"Free map + mean","compiled":"Compiled pair"}
out=["# AM-04 · Paired-location tables\n",
     "The two nine-band lists use the same sites. Each file bundle contains two heads. Reported scores are means of the three inherited probes. Kernel and feature errors are relative Frobenius norms. The clock measures generation or a complete 16-image batch, in milliseconds.\n"]
for k,v in d["lists"].items():
    out.extend([f"## List {k}\n",
        "| Generator | Total B | Accuracy | Macro F1 | Agreement | Kernel error | Feature error |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for m,row in v["means"].items():
        cols=" | ".join(format(row[col],".5f") for col in ["accuracy","macro_f1","agreement","kernel","feature"])
        out.append("| "+labels[m]+" | "+format(row["bytes"],",")+" | "+cols+" |")
    out.extend(["","| Generator | Gen MACs | Gen median | Gen p95 | Batch median | Batch p95 | Images/s |",
                "|---|---:|---:|---:|---:|---:|---:|"])
    for m,t in a["lists"][k]["timing"].items():
        cost=a["lists"][k]["methods"][m]["generator_mac"]
        cols=[t[q][z] for q in ("generator","batch16") for z in ("median_ms","p95_ms")]
        cols+=[16000/cols[2]]
        out.append("| "+labels[m]+" | "+format(cost,",")+" | "+" | ".join(format(x,".3f") for x in cols)+" |")
    out.extend(["","| Paired contrast | Accuracy change | 95% low | 95% high |","|---|---:|---:|---:|"])
    for target,control in [("rank8_dc","native"),("rank8_dc","rank8"),("rank8_dc","rank8_ac"),
                            ("rank8_dc","rank9"),("rank8_dc","rank11"),("mirror_dc","free_dc"),
                            ("mirror_dc","rank11")]:
        diff=v["means"][target]["accuracy"]-v["means"][control]["accuracy"]
        lo,hi=a["lists"][k]["intervals"][target][control]
        out.append(f"| {labels[target]} minus {labels[control]} | {diff:+.5f} | {lo:+.5f} | {hi:+.5f} |")
    out.append("")
(root/"TABLES.md").write_text("\n".join(out))
