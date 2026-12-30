from pathlib import Path
import json, csv, statistics, hashlib

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = [
    c + "-" + m
    for c in "AB"
    for m in ("hard32-fixed", "soft32-fixed", "hard32", "soft32")
]
assert len(r) == 24 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}


def avg(m, k, s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(c, s):
    h = c + "-hard32-fixed"
    t = c + "-soft32-fixed"
    return (
        avg(t, "nll", s) + 0.0005 <= avg(h, "nll", s)
        and avg(t, "model", s) <= avg(h, "model", s) + 4
        and avg(t, "eval_s", s) <= 1.2 * avg(h, "eval_s", s)
    )


for c in "AB":
    for s in seeds:
        group = [x for x in r if x["mode"].startswith(c) and x["seed"] == s]
        for k in [
            "feat_sha",
            "base_sha",
            "low_acc",
            "high_acc",
            "low_gap",
            "high_gap",
            "accuracy",
        ]:
            assert len({a[k] for a in group}) == 1
        for x in group:
            if x["mode"].endswith("-fixed"):
                assert x["scale"] == 0.5 and x["temp"] == (
                    4 if "soft" in x["mode"] else 0
                )
            for suffix, key in [
                ("", "nll"),
                ("_low", "low_loss"),
                ("_high", "high_loss"),
            ]:
                assert (
                    abs(
                        x[key]
                        - statistics.mean(x["book" + str(i) + suffix] for i in range(3))
                    )
                    < 1e-10
                )
wins = {c: sum(gate(c, s) for s in seeds) for c in "AB"}
status = "PROMISING" if all(gate(c, None) and wins[c] >= 2 for c in "AB") else "FAIL"
lines = []
for m in modes:
    v = lambda k: avg(m, k)
    lines.append(
        f"| {m} | {v('model')} | {v('nll'):.7f} | {v('low_loss'):.7f} | {v('high_loss'):.7f} | {v('low_acc'):.2%} | {v('high_acc'):.2%} | {v('eval_s') * 1000:.3f} |"
    )
report = (
    f"""# C36 | Fixed mixture

H — {p["hypothesis"]}

T — {seeds} within each corpus. Low and high refer to bottom and top quartiles of the score gap within each book.

| mode | bytes | NLL | low NLL | high NLL | low accuracy | high accuracy | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    + "\n".join(lines)
    + f"""

D — {status}. Gates out of three {wins}.

C — Margin also tracks local text composition. The same fixed temperature may over-smooth confident decisions. This comparison does not isolate uncertainty causally.

U — Transfer to novel domains and learned routing.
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
            freeze="845fd4a59a8fb1edbaa0a4bd99b5755a418d6646",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
