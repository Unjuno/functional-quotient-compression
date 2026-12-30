from pathlib import Path
import json, csv, statistics, hashlib

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = ["frequency", "implicit", "inverse", "q4six", "static", "weighted"]
books = ["book" + str(i) for i in range(6)]
assert len(r) == 18 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}


def avg(m, k, s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(s):
    v = lambda m: avg(m, "nll", s)

    return (
        v("inverse") + 0.0002 <= v("static")
        and v("inverse") <= min(v("frequency") + 0.0005, v("weighted") + 0.001)
        and avg("inverse", "eval_s", s) <= 1.2 * avg("frequency", "eval_s", s)
        and avg("frequency", "model", s) - avg("inverse", "model", s) >= 15
    )


for s in seeds:
    assert len({a["base_sha"] for a in r if a["seed"] == s}) == 1
    b = lambda m: avg(m, "model", s)
    assert (
        b("frequency")
        == b("weighted")
        == b("q4six")
        == b("implicit") + 15
        == b("inverse") + 15
        == b("static") + 15
    )
    assert avg("frequency", "overlap", s) == 49
for x in r:
    assert abs(x["nll"] - statistics.mean(x[b] for b in books)) < 1e-10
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
        f"| {m} | {v('model')} | {v('nll'):.7f} | {v('single_s') * 1000:.3f} | {v('eval_s') * 1000:.3f} | {v('p95_32') * 1000:.3f} | {1000 * v('load_s'):.3f} | {v('overlap'):.1f} | {m in front} |"
    )
report = (
    f"""# C46 | Inverse norm replication

H — {p["hypothesis"]}

T — {seeds}. Uniform mean over six books. CPU ms. All arms use the same checkpoint per seed.

| mode | bytes | NLL | B1 | B32 | B32 P95 | load | overlap of 49 (-1 for Q4) | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/3 gates.

Fact — NLL difference inverse minus frequency by book {[round(avg("inverse", k) - avg("frequency", k), 6) for k in books]}.

C — Embedding norm may reflect contextual diversity instead of frequency. Static character classes could explain any benefit.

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
            freeze="473b4c493c21b17d4d876cb3538494eb5611c80e",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
