import csv, statistics, hashlib, json
from pathlib import Path

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
eligible = ["joint", "widepair@4-group", "widepair@4-batch"]
modes = eligible + ["hidden", "output", "both", "joint-true", "identity"]
assert len(r) == 48 and {(a["seed"], a["mode"]) for a in r} == {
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


for seed in seeds:
    assert (
        len(
            {
                (a["sha"], a["model"], a["scale"])
                for a in r
                if a["seed"] == seed and not a["mode"].startswith("joint")
            }
        )
        == 1
    )
    assert (
        len(
            {a["sha"] for a in r if a["seed"] == seed and a["mode"].startswith("joint")}
        )
        == 1
    )
arms = ["widepair@4-batch", "hidden", "output", "both", "joint-true", "identity"]


def gate(s):
    return avg("both", s=s) + 0.002 <= min(avg(m, s=s) for m in ["joint-true", arms[0]])


base = avg(arms[0])
h, o, t = [base - avg(m) for m in arms[1:4]]
detail = [
    f"Mean reductions from inferred addresses. Hidden {h:+.6f}, output {o:+.6f}, both {t:+.6f}, interaction {t - h - o:+.6f}.",
    f"Gain advantage over joint with true output addresses {avg('joint-true') - avg('both'):+.6f}. Macro routing accuracy {statistics.mean(avg('joint', b + '_accuracy') for b in books):.2%}.",
]
wins = sum(gate(s) for s in seeds)
status = "PROMISING" if gate(None) and wins >= 4 else "FAIL"


def dominates(a, b):
    gaps = [avg(a, k) - avg(b, k) for k in ["model", "eval_s", "nll"]]
    return max(gaps) <= 0 and min(gaps) < 0


front = [m for m in eligible if not any(dominates(a, m) for a in eligible)]
lines = []
for m in modes:
    v = lambda k: avg(m, k)
    lines.append(
        f"| {m} | {v('model')} | {v('nll'):.7f} | {v('single_s') * 1000:.3f} | {v('eval_s') * 1000:.3f} | {v('p95_32') * 1000:.3f} | {m in front} |"
    )
report = (
    f"""# C30 | Crossed address diagnosis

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

C — The hidden code may be weak even when correctly addressed. The validation multiplier was chosen under inferred routing.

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
            freeze="8ce2c346daf248cb019b15cd1849897236723c7d",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
