from pathlib import Path
import csv, statistics, hashlib, json

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
modes = p["controls"]
cost = json.load(open("runs/preflight.json"))
seeds = p["fresh"]
steps = (600,)
assert len(r) == 36 and {(x["seed"], x["step"], x["mode"]) for x in r} == {
    (s, t, m) for s in seeds for t in steps for m in modes
}
assert all(x["model"] == cost[x["mode"] + "8"] for x in r)


def avg(m, k="nll", s=None, t=600):
    return statistics.mean(
        x[k]
        for x in r
        if x["step"] == t
        and s in (None, x["seed"])
        and (x["mode"] == m or (m == "chosen" and x["mode"] == x["selected"]))
    )


def gate(s):
    a = lambda m: avg(m, s=s)
    return (
        a("widerotate") + 0.005 <= min(a(m) for m in modes if m != "widerotate")
        and avg("widerotate", "model", s) <= 13000
        and avg("widerotate", "model", s) <= avg("widegain", "model", s)
    )


wins = sum(gate(s) for s in seeds)
status = "PROMISING" if gate(None) and wins >= 6 else "FAIL"
front = {}
lines = []
for t in steps:

    def dominates(a, b):
        d = [avg(a, k, t=t) - avg(b, k, t=t) for k in ("nll", "model", "eval_s")]
        return min(d) < 0 and max(d) <= 0

    front[t] = [m for m in modes if not any(dominates(a, m) for a in modes)]
    for m in modes:
        lines.append(
            f"| {t} | {m} | {avg(m, 'validation', t=t):.5f} | {avg(m, t=t):.5f} | {avg(m, 'model', t=t)} | {1000 * avg(m, 'eval_s', t=t):.3f} | {m in front[t]} |"
        )
    for s in seeds:
        cap = [
            x for x in r if x["seed"] == s and x["step"] == t and x["model"] <= 13000
        ]
        assert all(
            x["selected"] == min(cap, key=lambda a: a["validation"])["mode"]
            for x in cap
        )
        lines.append(
            f"| {t} | pick {s} {cap[0]['selected']} | | {avg('chosen', s=s, t=t):.5f} | | regret {avg('chosen', s=s, t=t) - min(x['nll'] for x in cap):.5f} | |"
        )
delta = {s: avg("widerotate", s=s) - avg("widegain", s=s) for s in seeds}
mean = statistics.mean(delta.values())
total = sum((v - mean) ** 2 for v in delta.values())


def fraction(key):
    groups = {key(s) for s in seeds}
    assert len(groups) == 3
    return (
        3
        * sum(
            (statistics.mean(v for s, v in delta.items() if key(s) == g) - mean) ** 2
            for g in groups
        )
        / total
    )


init = fraction(lambda s: s // 10)
batch = fraction(lambda s: s % 10)
grid = "\n".join(
    "| "
    + str(i)
    + " | "
    + " | ".join(f"{delta[10 * i + j]:+.5f}" for j in range(1, 4))
    + " |"
    for i in range(1, 4)
)
report = (
    f"""# C10 | Crossed seeds
H — {p["hypothesis"]}

T — {seeds}. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/9 paired cells. Mean test NLL of selected exports at 600 updates {avg("chosen"):.6f}.

Rotation minus scalar gain in test nats per byte. Positive favors gain.

| initialization / batches | 1 | 2 | 3 |
|---|---:|---:|---:|
{grid}

Mean difference {mean:+.6f}. Observed sums of squares split into initialization {init:.2%}, batch stream {batch:.2%} and remainder {1 - init - batch:.2%}.

C — With one observation per cell the remainder includes interactions and any numerical noise. Cells share initializations or batches and all use one test sample.

U — Near-convergence, longer contexts and hardware quantization.
"""
)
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
            freeze="c5179b376e094a3a083c8449d309102113b2d566",
            reload_checks=len(r),
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
