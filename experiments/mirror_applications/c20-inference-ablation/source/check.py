import csv, hashlib, json, statistics
from pathlib import Path

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = ["joint", "full", "widerand@4"] + [
    b + t for b in ("widepair", "wideprex") for t in ("@4", "-off", "-mean")
]
assert len(r) == 27 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}
cost = {a["mode"]: a["model"] for a in json.load(open("runs/development.json"))}
for seed in seeds:
    for b in ("widepair", "wideprex"):
        assert (
            len(
                {
                    a["core_sha"]
                    for a in r
                    if a["mode"].startswith(b) and a["seed"] == seed
                }
            )
            == 1
        )
        assert cost[b + "-off"] == cost["joint"]
for a in r:
    assert (
        a["nll"] == statistics.mean([a["alice"], a["pride"], a["shake"]])
        and cost[a["mode"]] == a["model"]
    )
    if a["mode"] == "joint" or "-" in a["mode"]:
        assert a["swap_s"] == a["shake"]
        assert a["swap_a"] == a["alice"] and a["swap_p"] == a["pride"]


def avg(m, k="nll", seed=None):
    return statistics.mean(
        a[k] for a in r if a["mode"] == m and seed in (None, a["seed"])
    )


def gate(s):
    for b in ("widepair", "wideprex"):
        m = b + "@4"
        wrong = statistics.mean(avg(m, k, s) for k in ["swap_a", "swap_p", "swap_s"])
        if not (
            cost[m] - cost["joint"] <= 80
            and avg(m, seed=s) + 0.002
            <= min(wrong, *(avg(k, seed=s) for k in ["joint", b + "-mean", b + "-off"]))
            and avg(m, seed=s) <= avg("full", seed=s) + 0.03
        ):
            return False
    return True


wins = sum(gate(s) for s in seeds)
status = "PROMISING" if gate(None) and wins >= 2 else "FAIL"


def dominates(a, b):
    d = [avg(a, k) - avg(b, k) for k in ("model", "eval_s", "nll")]
    return max(d) <= 0 and min(d) < 0


front = [m for m in modes if not any(dominates(b, m) for b in modes)]
lines = []
for m in modes:
    v = lambda k: avg(m, k)
    lines.append(
        f"| {m} | {cost[m]} | {v('alice'):.5f} | {v('pride'):.5f} | {v('shake'):.5f} | {v('nll'):.5f} | {v('swap_a') - v('alice'):+.5f} | {v('swap_p') - v('pride'):+.5f} | {v('swap_s') - v('shake'):+.5f} | {1000 * v('eval_s'):.3f} | {m in front} |"
    )
report = (
    f"""# C20 | Inference ablations

H — {p["hypothesis"]}

T — {seeds}. Deployment costs cover three domains. Positive swap penalties mean the correct domain performed better.

| model | bytes | Alice | Pride | Shakespeare | mean NLL | swap Alice | swap Pride | swap Shakespeare | CPU ms | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
"""
    + "\n".join(lines)
    + f"""

D — {status}. {wins}/3 complete gates.

C — A shared model can infer the book from local context. Additive shifts may recover the same advantage at identical cost in bytes.

U — Held-out works, unknown addresses, and near convergence.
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
            freeze="2dfe7b10f814c4bc56d8937cde7fbb162a09cd7c",
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
