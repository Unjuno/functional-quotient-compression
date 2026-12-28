from core import decision, Path, json, hashlib
from statistics import mean

rows = json.loads(Path("runs/fresh.json").read_text())


def avg(m, k="accuracy"):
    return mean(r[k] for r in rows if r["method"] == m)


status = decision(rows)
secondary = avg("out") >= max(avg("in") + 0.03, avg("rank4") - 0.02) and avg(
    "out", "bytes"
) < avg("rank4", "bytes")
table = []
for m in dict.fromkeys(r["method"] for r in rows):
    table.append(
        f"|{m}|{avg(m, 'early'):.5f}|{avg(m):.5f}|{avg(m, 'nll'):.4f}|{avg(m, 'bytes')}|{avg(m, 'per_task')}|{1000 * avg(m, 'cold_s'):.3f}|{1000 * avg(m, 'warm_s'):.3f}|"
    )
report = (
    f"""# MA-1099 | {status}

## H · Hypothesis
G24 retains dense core and rank-four accuracy within one point while beating diagonal by a point and avoiding cheaper ties. Separately, fixed output directions with private input weights recover utility at reduced storage.

## T · Facts
Seeds 109901, 109902 and 109903. Parity MLP with one adapted matrix. Mean balanced accuracy over tasks 6–9 then splits. All ten roles charged. Timing covers the whole bank in ms. See README.md for MACs, samples and training.

|Method|100 steps|200 steps|Balanced NLL|Bank bytes|Code bytes per task|Cold|Warm|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    + "\n".join(table)
    + f"""

Output sharing minus input sharing at equal bytes by split, in percentage points:
""".replace("points:", "points")
    + " / ".join(
        f"{100 * (a['accuracy'] - b['accuracy']):+.2f}"
        for a, b in zip(
            [x for x in rows if x["method"] == "out"],
            [x for x in rows if x["method"] == "in"],
        )
    )
    + f"""

## D · Interpretation
Primary {status}. Mean rank-four accuracy {avg("rank4"):.5f}. G24 minus dense {avg("g24") - avg("dense"):+.5f}, G24 minus rank four {avg("g24") - avg("rank4"):+.5f}. Secondary numerical criterion met = {secondary}. Output sharing minus rank four {avg("out") - avg("rank4"):+.5f}. Compare independent rank one as a cheaper alternative.

## C · Counter-hypothesis
The scalar parity output may induce shared output directions. A fixed optimizer and zero initial gains can slow angle learning. Seed-sensitive independent fits limit the interpretation of rank four as a ceiling.

## U · Limits
Three reused-corpus splits, no writer holdout, no convergence guarantee. Rank-four sources cost extra training. No language transfer, speed superiority or capacity claim. The one-sided comparison does not isolate Mirror-specific behavior.
"""
)
for name in ["RESULTS.md", "STATUS.md"]:
    Path(name).write_text(report)
print(report)
