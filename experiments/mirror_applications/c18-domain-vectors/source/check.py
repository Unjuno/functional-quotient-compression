import csv, hashlib, json, statistics
from pathlib import Path

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = p["controls"]
assert len(r) == 18 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}
cost = {a["mode"]: a["model"] for a in json.load(open("runs/development.json"))}
assert cost["widepost"] == cost["wideprex"] == cost["widepair"] == cost["widerand"]
for a in r:
    assert (
        a["nll"] == statistics.mean([a["alice"], a["pride"], a["shake"]])
        and cost[a["mode"]] == a["model"]
    )
    if a["mode"] in ("joint", "wide"):
        assert a["swap_a"] == a["alice"] and a["swap_p"] == a["pride"]


def avg(m, k="nll", seed=None):
    return statistics.mean(
        a[k] for a in r if a["mode"] == m and seed in (None, a["seed"])
    )


def gate(s):
    for m in ("widepair",):
        v = lambda k: avg(m, k, s)
        if not (
            v("nll") + 0.002
            <= min(
                avg(k, seed=s) for k in ["joint", "widerand", "wideprex", "widepost"]
            )
            and v("nll") <= avg("full", seed=s) + 0.03
            and cost[m] <= 0.4 * cost["full"]
            and all(
                v(k) + 0.002 <= v("swap_" + k[0]) for k in ["alice", "pride", "shake"]
            )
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
    f"""# C18 | Domain vectors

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
            freeze="81414418d128d424eb62c0f4215e33ab049efdf2",
            gate_wins=wins,
            front=front,
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
