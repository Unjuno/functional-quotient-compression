import csv, hashlib, json, statistics
from pathlib import Path

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
oracle = ["full", "widepair@4", "wideprex@4"]
modes = (
    ["joint", "joint-r256"]
    + [b + t for b in ("widepair", "wideprex") for t in ("-off", "-mean")]
    + [m + t for m in oracle for t in ("", "-r32", "-r256")]
)
assert len(r) == 45 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}
cost = {a["mode"]: a["model"] for a in json.load(open("runs/development.json"))}
for a in r:
    assert (
        a["nll"] == statistics.mean([a[k] for k in ["alice", "pride", "shake"]])
        and cost[a["mode"]] == a["model"]
    )
    if "-r" in a["mode"]:
        b = a["mode"].split("-r")[0]
        assert 0 <= a["accuracy"] <= 1 and cost[a["mode"]] == cost[b] + 311 + 4 * (
            b == "joint"
        )
        assert any(
            x["mode"] == b and x["seed"] == a["seed"] and x["sha"] == a["base_sha"]
            for x in r
        )


def avg(m, k="nll", seed=None):
    return statistics.mean(
        a[k] for a in r if a["mode"] == m and seed in (None, a["seed"])
    )


def gate(s):
    for b in ("widepair", "wideprex"):
        m = b + "@4-r256"
        y = avg(m, seed=s)
        if not (
            cost[m] - cost["joint"] <= 450
            and y + 0.002 <= min(avg(k, seed=s) for k in ["joint", "joint-r256"])
            and y <= avg(b + "@4", seed=s) + 0.003
        ):
            return False
    return True


wins = sum(gate(s) for s in seeds)
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"


def dominates(a, b):
    d = [avg(a, k) - avg(b, k) for k in ("model", "eval_s", "nll")]
    return max(d) <= 0 and min(d) < 0


eligible = [m for m in modes if m not in oracle]
front = [m for m in eligible if not any(dominates(b, m) for b in eligible)]
lines = []
for m in modes:
    acc = (
        f"{avg(m, 'accuracy'):.2%}"
        if "-r" in m
        else ("oracle" if m in oracle else "none")
    )
    lines.append(
        f"| {m} | {cost[m]} | {avg(m):.6f} | {acc} | {avg(m, 'eval_s') * 1000:.3f} | {m in front} |"
    )
report = (
    f"""# C22 | History logit control

H — {p["hypothesis"]}

T — {seeds}. Strictly preceding 32 or 256 bytes. Three books, 256 windows each. Unlabeled frontier only.

| mode | bytes | macro NLL | routing accuracy | ms | Pareto |
|---|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

Validation-selected multipliers {[a["scale"] for a in r if a["mode"] == "joint-r256"]}.

D — {status}. {wins}/3 complete gates.

C — Extra context alone could explain a gain. Dispatch time is sensitive to group size.

U — Unseen books, mixed streams, native packed execution.
"""
)
Path("STATUS.md").write_text(report)
files = [
    "PROTOCOL.json",
    "source/run.py",
    "source/check.py",
    "tests/test_packet.py",
    "FREEZE.md",
    "runs/development.json",
    "runs/fresh.json",
    "RESULTS_CORE.csv",
    "STATUS.md",
    "README.md",
]
Path("VERIFICATION.json").write_text(
    json.dumps(
        dict(
            decision=status,
            freeze="767d61839ba972f009bf53e3d34e06b3ac7ffdab",
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
