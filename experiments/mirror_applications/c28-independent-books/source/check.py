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
assert len(r) == 30 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}
books = ["frankenstein", "holmes", "moby"]
for b in books:
    assert len({(a[b + "_sha"], a[b + "_targets"]) for a in r}) == 1
    assert r[0][b + "_targets"] > 0 and r[0][b + "_targets"] % 32 == 0
for a in r:
    assert abs(statistics.mean(a[b] for b in books) - a["nll"]) < 1e-10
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


arms = ["widepair@4-batch", "wideprex@4-batch"]


def gate(s):
    return max(a["max_diff"] for a in r if s in (None, a["seed"])) <= 1e-5 and all(
        avg(m, "eval_s", s) <= 1.2 * avg("joint", "eval_s", s)
        and avg(m, "model", s) <= avg("joint", "model", s) + 80
        and avg(m, s=s) + 0.002 <= avg("joint", s=s)
        for m in ["widepair@4-batch"]
    )


deltas = {m: [avg("joint", s=s) - avg(m, s=s) for s in seeds] for m in arms}
detail = []
for m, v in deltas.items():
    loo = [statistics.mean(v[:i] + v[i + 1 :]) for i in range(len(v))]
    detail.append(
        f"{m} paired improvements {', '.join(f'{x:+.6f}' for x in v)}. Leave-one-out mean range {min(loo):+.6f} to {max(loo):+.6f}."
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
    lines.append(
        f"| {m} | {v('model')} | {v('nll'):.7f} | {v('single_s') * 1000:.3f} | {v('eval_s') * 1000:.3f} | {v('p95_32') * 1000:.3f} | {m in front} |"
    )
report = (
    f"""# C28 | Independent books

H — {p["hypothesis"]}

T — {seeds}. Mean of seed timings in ms. All arms include the output correction. Maximum absolute logit discrepancy {max(a["max_diff"] for a in r):.3g}.

| mode | bytes | NLL | B1 | B32 | B32 P95 | Pareto |
|---|---:|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

Targets per book {[(b, r[0][b + "_targets"]) for b in books]}.

Mean NLL by book in the order above

{chr(10).join(m + " " + ", ".join(f"{avg(m, b):.6f}" for b in books) for m in ["joint"] + arms)}

D — {status}. {wins}/6 gates.

{detail[0]}

{detail[1]}

C — Training and validation variation may outweigh incremental code gains.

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
            freeze="469b8b0aca7f6f8cef5bf46132b9db5b7dbdfcc0",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
