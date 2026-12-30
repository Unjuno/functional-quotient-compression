from pathlib import Path
import csv, statistics, hashlib, json

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
modes = p["controls"]
assert len(r) == 21 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in p["fresh"] for m in modes
}


def avg(m, k="nll", s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def interaction(s):
    return sum(
        sign * avg(m, s=s)
        for sign, m in zip([1, -1, -1, 1], ["both", "rotate", "rank1", "tie"])
    )


def gate(s):
    return (
        interaction(s) < 0
        and avg("both", s=s) + 0.005
        <= min(avg(m, s=s) for m in ["rank1", "rotate", "rank2"])
        and avg("both", "model", s) <= 0.8 * avg("independent", "model", s)
    )


wins = sum(map(gate, p["fresh"]))
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"


def dominates(m, n):
    d = [avg(m, k) - avg(n, k) for k in ["nll", "model", "eval_s"]]
    return max(d) <= 0 and min(d) < 0


front = [n for n in modes if not any(dominates(m, n) for m in modes)]
table = "\n".join(
    f"| {m} | {avg(m):.6f} | {avg(m, 'model')} | {1000 * avg(m, 'eval_s'):.4f} | {avg(m, 'fit_s'):.3f} | {m in front} |"
    for m in modes
)
report = f"""# C01 | Factorial depth test

H — {p["hypothesis"]}

T — Fresh seeds {p["fresh"]}. Tiny Shakespeare, same data and initialization schedule across methods. Means over seeds.

| method | NLL | bytes | batch ms | training s | Pareto |
|---|---:|---:|---:|---:|---|
{table}

Interaction {interaction(None):.6f} nats. Per-seed values {[round(interaction(s), 6) for s in p["fresh"]]}. Gate wins {wins}/3.

D — {status} at fixed training budget. Frontier membership depends on measured CPU latency.

C — Gain modulation or higher rank can explain changes due to parameter count. Small differences can reflect training variability.

U — Sparse routing, convergence, external corpora and larger models.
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
            freeze="5068f1b2",
            reload_checks=len(r),
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
