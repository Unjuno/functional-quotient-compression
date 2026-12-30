from pathlib import Path
import csv, statistics, hashlib, json

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
modes = [m + suffix for m in p["controls"] for suffix in ["_32", "_8"]]
cost = json.load(open("runs/preflight.json"))
assert all(row["model"] == cost[row["mode"].replace("_", "")] for row in r)
assert len(r) == 60 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in p["fresh"] for m in modes
}


def avg(m, k="nll", s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(s):
    a = lambda m: avg(m, s=s)
    return (
        a("gain_8") + 0.005 <= min(a("tie_8"), a("rotate_8"), a("fixedgain_8"))
        and a("gain_8") <= min(a("untied_8") + 0.03, a("gain_32") + 0.005)
        and avg("gain_8", "model", s) <= 0.8 * avg("untied_8", "model", s)
        and avg("gain_8", "minority", s) >= 0.1
    )


wins = sum(map(gate, p["fresh"]))
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"


def dominates(m, n):
    d = [avg(m, k) - avg(n, k) for k in ["nll", "model", "eval_s"]]
    return max(d) <= 0 and min(d) < 0


front = [n for n in modes if not any(dominates(m, n) for m in modes)]
table = "\n".join(
    f"| {m} | {avg(m, 'flip'):.5f} | {avg(m, 'minority'):.4f} | {avg(m):.6f} | {avg(m, 'model')} | {1000 * avg(m, 'eval_s'):.4f} | {avg(m, 'fit_s'):.3f} | {m in front} |"
    for m in modes
)
report = f"""# C07 | Independent corpus and routing

H — {p["hypothesis"]}

T — Fresh seeds {p["fresh"]}. Alice UTF-8 bytes, same data and initialization schedule across methods. Means over seeds.

| method | flips | minority | NLL | bytes | batch ms | training s | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
{table}

INT8 gain minus tie, learned {avg("gain_8") - avg("tie_8"):.6f}, fixed {avg("fixedgain_8") - avg("fixedtie_8"):.6f}. Negative means improvement.

Gate wins {wins}/3.

D — {status} at fixed training budget. Frontier membership depends on measured CPU latency.

C — Rotations have identical payload. The tied pool already routes according to layer-specific weights. Small differences can reflect training variability.

U — Routing stability, convergence, external corpora and larger models.
"""
Path("STATUS.md").write_text(report)
files = [
    "PROTOCOL.json",
    "RESULTS_CORE.csv",
    "source/run.py",
    "source/check.py",
    "source/preflight.py",
    "runs/preflight.json",
    "tests/test_model.py",
    "runs/development.json",
    "runs/fresh.json",
    "STATUS.md",
]
Path("VERIFICATION.json").write_text(
    json.dumps(
        dict(
            decision=status,
            freeze="3ca2fe0b9517e03a61e1fbbb445e8dafd882493e",
            reload_checks=len(r),
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
