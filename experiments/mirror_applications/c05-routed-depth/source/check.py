from pathlib import Path
import csv, statistics, hashlib, json

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
modes = p["controls"]
assert len(r) == 18 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in p["fresh"] for m in modes
}


def avg(m, k="nll", s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(s):
    a = lambda m: avg(m, s=s)
    return (
        a("rotate") + 0.005 <= min(a("tie"), a("gain"))
        and a("rotate") <= a("untied") + 0.02
        and avg("rotate", "model", s) <= 0.65 * avg("untied", "model", s)
        and avg("rotate", "minority", s) >= 0.1
    )


wins = sum(map(gate, p["fresh"]))
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"


def dominates(m, n):
    d = [avg(m, k) - avg(n, k) for k in ["nll", "model", "eval_s"]]
    return max(d) <= 0 and min(d) < 0


front = [n for n in modes if not any(dominates(m, n) for m in modes)]
table = "\n".join(
    f"| {m} | {avg(m, 'minority'):.4f} | {avg(m):.6f} | {avg(m, 'model')} | {1000 * avg(m, 'eval_s'):.4f} | {avg(m, 'fit_s'):.3f} | {m in front} |"
    for m in modes
)
report = f"""# C05 | Learned routing

H — {p["hypothesis"]}

T — Fresh seeds {p["fresh"]}. Tiny Shakespeare, same data and initialization schedule across methods. Means over seeds.

| method | minority | NLL | bytes | batch ms | training s | Pareto |
|---|---:|---:|---:|---:|---:|---|
{table}

Gate wins {wins}/3.

D — {status} at fixed training budget. Frontier membership depends on measured CPU latency.

C — Scalar gains have identical payload. The tied pool already routes according to layer-specific weights. Small differences can reflect training variability.

U — Routing stability, convergence, external corpora and larger models.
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
            freeze="1c68f4c7767a0ee7528f0935a1dcb453eb1b53e1",
            reload_checks=len(r),
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
