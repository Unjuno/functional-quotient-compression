import csv, statistics, hashlib, json
from pathlib import Path

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = ["hard0", "hard32", "soft0", "soft32"]
assert len(r) == 24 and {(a["seed"], a["mode"]) for a in r} == {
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
    y = lambda m: avg(m, "nll", s)
    return (
        y("soft32") + 0.0005 <= min(y("hard0"), y("hard32"), y("soft0"))
        and avg("soft32", "model", s) <= avg("hard0", "model", s) + 166
        and avg("soft32", "eval_s", s) <= 1.2 * avg("hard0", "eval_s", s)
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
    assert (
        v("model") - avg("hard0", "model")
        == {"hard0": 0, "hard32": 162, "soft0": 4, "soft32": 166}[m]
    )
    lines.append(
        f"| {m} | {v('model')} | {v('nll'):.7f} | {v('accuracy'):.2%} | {v('single_s') * 1000:.3f} | {v('eval_s') * 1000:.3f} | {v('p95_32') * 1000:.3f} | {m in front} |"
    )


def margin(s):
    return min(avg(m, "nll", s) for m in ["hard0", "soft0", "hard32"]) - avg(
        "soft32", "nll", s
    )


interaction = (
    avg("soft0", "nll")
    + avg("hard32", "nll")
    - avg("hard0", "nll")
    - avg("soft32", "nll")
)
report = (
    f"""# C33 | Soft bigram replication

H — {p["hypothesis"]}

T — {seeds}. Same backbone, independently calibrated output corrections, one selector per arm. CPU ms.

| mode | bytes | NLL | accuracy | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/6 gates.

Paired improvements over the strongest alternative per seed {[round(margin(s), 7) for s in seeds]}. Beyond-additive improvement {interaction:+.7f}.

C — Sparse score increments can distort the balance of evidence between books. Higher label accuracy alone need not improve token likelihood.

U — Longer histories, calibration transfer and unseen works.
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
            freeze="1f70d65dbc8a704093e804c033967ec5fee523f6",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
