from pathlib import Path
import json, hashlib, statistics, csv

p = json.load(open("PROTOCOL.json"))
rows = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in r.items()} for r in rows
]
modes = sorted({r["mode"] for r in rows})
assert (
    len(modes) == 12
    and len(rows) == 36
    and len({(r["seed"], r["mode"]) for r in rows if r["seed"] in p["fresh"]}) == 36
)


def avg(m, k="mae", s=None):
    return statistics.mean(
        r[k] for r in rows if r["mode"] == m and s in (None, r["seed"])
    )


def gate(s):
    return avg("rank_val", s=s) <= 0.995 * min(
        avg(m, s=s) for m in ("shared", "rank_quarter", "dense_val")
    ) and avg("rank_val", "model", s) <= 0.25 * avg("dense_val", "model", s)


def dominates(a, b):
    d = [avg(a, k) - avg(b, k) for k in ["mae", "model", "eval_s"]]
    return min(d) < 0 and max(d) <= 0


front = [b for b in modes if not any(dominates(a, b) for a in modes)]
wins = sum(gate(s) for s in p["fresh"])
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"
table = "\n".join(
    f"| {m} | {avg(m):.6f} | {avg(m, 'useful'):.2f} | {avg(m, 'model')} | {1e6 * avg(m, 'eval_s'):.2f} | {m in front} |"
    for m in modes
)
report = f"""# {p["experiment_id"]} | Cross-plant forecasts
H — {p["hypothesis"]}

T — {p["fresh"]}. Three resamples of the same tasks. Means across seeds.

| method | MAE | within tolerance of full / 84 | bytes | batch µs | Pareto |
|---|---:|---:|---:|---:|---|
{table}

Selected rank-one counts for 0, .125, .25, .5, 1 by seed {[(r["seed"], r["choices"]) for r in rows if r["mode"] == "rank_val"]}.

D — {status}. {wins}/3 gate wins.

C — Constraining the deviation from the shared predictor may regularize short, overlapping calibration histories. Dense local fitting is no oracle.

U — New plants, longer histories and causal effects of temporal drift.
"""
Path("STATUS.md").write_text(report)
files = [
    "PROTOCOL.json",
    "RESULTS_CORE.csv",
    "source/run.py",
    "source/check.py",
    "tests/test_model.py",
    "runs/development.json",
    "runs/fresh.json",
    "STATUS.md",
]
Path("VERIFICATION.json").write_text(
    json.dumps(
        dict(
            decision=status,
            freeze="2d640e20cd6f65cee3b9d58be04b9dbc8c62ac93",
            reload_checks=len(rows),
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
