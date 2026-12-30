import csv, statistics, hashlib, json
from pathlib import Path

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = ["joint"] + [
    m + t for m in ["widepair@4", "wideprex@4"] for t in ["-group", "-batch"]
]
assert len(r) == 15 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}
for a in r:
    if a["mode"].endswith("-batch"):
        ref = next(
            b
            for b in r
            if b["seed"] == a["seed"]
            and b["mode"] == a["mode"].replace("-batch", "-group")
        )
        assert a["sha"] == ref["sha"] and a["model"] == ref["model"]


def avg(m, k="nll", s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(s):
    t = lambda m: avg(m, "eval_s", s)
    m = "widepair@4-batch"
    return (
        max(a["max_diff"] for a in r if s in (None, a["seed"])) <= 1e-5
        and t(m) <= min(0.85 * t("widepair@4-group"), 1.20 * t("joint"))
        and avg(m, s=s) + 0.002 <= avg("joint", s=s)
    )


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
    f"""# C24 | Mixed batches

H — {p["hypothesis"]}

T — {seeds}. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy {max(a["max_diff"] for a in r):.3g}.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/3 gates.

C — Grouping has Python overhead and small matrix kernels. Speed differences may change with compiled dispatch.

U — GPU, memory peaks, new corpora and unseen domains.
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
            freeze="32566ae3808430a2fef98a2accc4b17ae978d364",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
