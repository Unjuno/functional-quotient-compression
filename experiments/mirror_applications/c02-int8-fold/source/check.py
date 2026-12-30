from pathlib import Path
import csv, statistics, hashlib, json

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
modes = sorted(set(a["mode"] for a in r))
assert len(r) == 30 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in p["fresh"] for m in modes
}


def avg(m, k="nll", s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(s):
    return (
        avg("fold8", s=s) + 0.005 <= avg("tie8", s=s)
        and avg("fold8", s=s) <= avg("independent8", s=s) + 0.01
        and avg("fold8", "model", s) <= 0.85 * avg("independent8", "model", s)
        and avg("fold8", "eval_s", s) <= avg("rotate8", "eval_s", s)
    )


for a in r:
    if a["mode"].startswith("fold"):
        assert a["diff"] < 1e-4 and any(
            b["seed"] == a["seed"]
            and b["mode"] == a["mode"].replace("fold", "rotate")
            and b["sha"] == a["sha"]
            for b in r
        )
wins = sum(map(gate, p["fresh"]))
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"


def dominates(m, n):
    d = [avg(m, k) - avg(n, k) for k in ["nll", "model", "eval_s"]]
    return max(d) <= 0 and min(d) < 0


front = [n for n in modes if not any(dominates(m, n) for m in modes)]
table = "\n".join(
    f"| {m.replace('rank132', 'rank1 FP32').replace('rank18', 'rank1 INT8')} | {avg(m):.6f} | {avg(m, 'model')} | {avg(m, 'ram')} | {1000 * avg(m, 'eval_s'):.4f} | {1000 * avg(m, 'fold_s'):.4f} | {m in front} |"
    for m in modes
)
report = f"""# C02 | Folding after quantization
H — {p["hypothesis"]}

T — {p["fresh"]}. Same training budget as C01 with new seeds and test interval. Means across seeds.

| method | NLL | bytes | resident parameters B | batch ms | one-time fold ms | Pareto |
|---|---:|---:|---:|---:|---:|---|
{table}

Maximum last-logit discrepancy {max(a["diff"] for a in r):.6g}. Gate wins {wins}/3.

D — {status} for fixed-budget character prediction.

C — Ordinary quantization also compresses independent weights. Folding expands shared weights into separate matrices, exchanging memory for speed.

U — Quantized execution kernels, convergence and sequence scaling.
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
            freeze="5b443519",
            reload_checks=24,
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
