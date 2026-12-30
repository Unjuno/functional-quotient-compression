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
assert len(r) == 18 and {(x["seed"], x["step"], x["mode"]) for x in r} == {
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
        a("wideangles") + 0.002
        <= min(a("widegain"), a("wide"), a("wideall"), a("widepair"))
        and a("wideangles") <= a("full") + 0.03
    )


for seed in seeds:
    group = [x for x in r if x["seed"] == seed]
    assert len({x["base_sha"] for x in group}) == 1
    assert sorted(x["adapt_params"] for x in group)[:5] == [0, 4, 4, 32, 32]
    assert avg("widegain", "model", seed) == avg("wideall", "model", seed)

    assert (
        avg("wideangles", "model", seed)
        == avg("widepair", "model", seed)
        == avg("wide", "model", seed) + 128
    )

wins = sum(gate(s) for s in seeds)
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"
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
report = (
    f"""# C13 | Private plane budget
H — {p["hypothesis"]}

T — {seeds}. INT8 storage, FP32 compute. Picks report individual test NLL and regret in nats against the best eligible test score. All other rows are means.

| updates | method | validation | test | bytes | ms or regret | Pareto |
|---|---|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/3 late gates. Mean test NLL of selected exports at 600 updates {avg("chosen"):.6f}.

C — Independent angles still preserve each pair norm, whereas gains can adjust it. Full continuation changes all weights and uses the same extra batches as coordinate tuning. The unchanged control gets no extra updates.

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
            freeze="af04e54161b05ace042a6c7439aa2fbd818cd28e",
            reload_checks=len(r),
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
