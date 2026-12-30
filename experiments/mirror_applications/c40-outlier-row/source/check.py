from pathlib import Path
import json, csv, statistics, hashlib, ast

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = ["none", "pooled3", "hard6", "soft6", "q4six", "outlier", "central"]
books = ["book" + str(i) for i in range(6)]
assert len(r) == 21 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}


def avg(m, k, s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(s):
    v = lambda m: avg(m, "nll", s)
    return (
        v("outlier") + 0.001 <= v("pooled3")
        and v("outlier") <= v("q4six") + 0.0005
        and sum(avg("outlier", k, s) < avg("pooled3", k, s) for k in books) >= 4
        and avg("outlier", "model", s) == avg("pooled3", "model", s)
        and avg("outlier", "eval_s", s) <= 1.2 * avg("pooled3", "eval_s", s)
    )


for s in seeds:
    assert len({a["base_sha"] for a in r if a["seed"] == s}) == 1
    b = lambda m: avg(m, "model", s)
    assert b("outlier") == b("central") == b("q4six") == b("pooled3")
    assert b("soft6") == b("hard6") == 2 * b("pooled3") - b("none") - 18
for x in r:
    assert abs(x["nll"] - statistics.mean(x[b] for b in books)) < 1e-10
    if x["mode"] in ("pooled3", "central", "outlier"):
        assert sorted(
            i for pair in ast.literal_eval(x["assignment"]) for i in pair
        ) == list(range(6))
wins = sum(gate(s) for s in seeds)
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"


def dominates(a, b):
    gaps = [avg(a, k) - avg(b, k) for k in ["model", "eval_s", "nll"]]
    return max(gaps) <= 0 and min(gaps) < 0


front = [m for m in modes if not any(dominates(a, m) for a in modes)]
lines = []
for m in modes:
    v = lambda k: avg(m, k)
    lines.append(
        f"| {m} | {v('model')} | {v('nll'):.7f} | {v('single_s') * 1000:.3f} | {v('eval_s') * 1000:.3f} | {v('p95_32') * 1000:.3f} | {m in front} |"
    )
report = (
    f"""# C40 | Outlier allocation

H — {p["hypothesis"]}

T — {seeds}. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/3 gates.

NLL reduction from pooled3 to outlier in book order {[round(avg("pooled3", k) - avg("outlier", k), 6) for k in books]}.

Forced singleton first, zero-based book indices {[(x["seed"], x["mode"], x["assignment"]) for x in r if x["mode"] in ("central", "outlier")]}.

C — Any singleton could help regardless of divergence. Pooling can lose signal even if the network has no extra independent functions.

U — Independent capacity and cross-corpus transfer.
"""
)
Path("STATUS.md").write_text(report)
files = [
    "source/run.py",
    "source/check.py",
    "tests/test_packet.py",
    "PROTOCOL.json",
    "FREEZE.md",
    "runs/development.json",
    "runs/fresh.json",
    "RESULTS_CORE.csv",
    "README.md",
    "STATUS.md",
]
Path("VERIFICATION.json").write_text(
    json.dumps(
        dict(
            decision=status,
            gate_wins=wins,
            front=front,
            freeze="ae0bc3d7e3bcaf13373d5478734d5ced64163b38",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
