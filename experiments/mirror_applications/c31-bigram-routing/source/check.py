import csv, statistics, hashlib, json
from pathlib import Path

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = ["uni", "bi32", "bi128"]
assert len(r) == 18 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}
for s in seeds:
    assert len({a["base_sha"] for a in r if a["seed"] == s}) == 1
for a in r:
    for suffix, k in [("", "nll"), ("_accuracy", "accuracy")]:
        assert (
            abs(
                a[k]
                - statistics.mean(
                    a[b + suffix] for b in ["frankenstein", "holmes", "moby"]
                )
            )
            < 1e-10
        )


def avg(m, k, s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(s):
    u = lambda k: avg("uni", k, s)
    b = lambda k: avg("bi128", k, s)
    return (
        b("accuracy") >= u("accuracy") + 0.05
        and b("nll") + 0.001 <= u("nll")
        and b("model") <= u("model") + 700
        and b("eval_s") <= 1.2 * u("eval_s")
    )


wins = sum(gate(s) for s in seeds)
status = "PROMISING" if gate(None) and wins >= 4 else "FAIL"


def dominates(a, b):
    gaps = [avg(a, k) - avg(b, k) for k in ["model", "eval_s", "nll"]]
    return max(gaps) <= 0 and min(gaps) < 0


front = [m for m in modes if not any(dominates(a, m) for a in modes)]
lines = []
for m in modes:
    v = lambda k: avg(m, k)
    assert v("model") - avg("uni", "model") == {"uni": 0, "bi32": 162, "bi128": 642}[m]
    lines.append(
        f"| {m} | {v('model')} | {v('nll'):.7f} | {v('accuracy'):.2%} | {v('single_s') * 1000:.3f} | {v('eval_s') * 1000:.3f} | {v('p95_32') * 1000:.3f} | {m in front} |"
    )
report = (
    f"""# C31 | Sparse bigrams

H — {p["hypothesis"]}

T — {seeds}. Same backbone and output correction, one selector per arm. CPU ms.

| mode | bytes | NLL | accuracy | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/6 gates.

C — Sparse score increments can distort the balance of evidence between books. Higher label accuracy alone need not improve token likelihood.

U — Longer histories, separately calibrated selection and unseen works.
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
            freeze="3fc9b7f9a5ed7dc7e05ce12d38721ba8c216e103",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
