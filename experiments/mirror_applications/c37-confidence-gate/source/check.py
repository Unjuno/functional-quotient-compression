from pathlib import Path
import json, csv, statistics, hashlib

p = json.load(open("PROTOCOL.json"))
r = json.load(open("runs/fresh.json"))
assert list(csv.DictReader(open("RESULTS_CORE.csv"))) == [
    {k: str(v) for k, v in a.items()} for a in r
]
seeds = p["fresh"]
modes = [c + "-" + m for c in "AB" for m in ("hard32", "gate32", "soft32")]
assert len(r) == 18 and {(a["seed"], a["mode"]) for a in r} == {
    (s, m) for s in seeds for m in modes
}


def avg(m, k, s=None):
    return statistics.mean(a[k] for a in r if a["mode"] == m and s in (None, a["seed"]))


def gate(c, s):
    h = c + "-gate32"
    t = c + "-soft32"
    return (
        avg(t, "nll", s) + 0.0005 <= min(avg(h, "nll", s), avg(c + "-hard32", "nll", s))
        and avg(t, "model", s) == avg(h, "model", s)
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
            if "hard" not in x["mode"]:
                assert x["temp"] in [0.5, 1, 2, 4, 8]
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
    f"""# C37 | Confidence control

H — {p["hypothesis"]}

T — {seeds} within each corpus. Low and high refer to bottom and top quartiles of the score gap within each book.

| mode | bytes | NLL | low NLL | high NLL | low accuracy | high accuracy | ms |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    + "\n".join(lines)
    + f"""

D — {status}. Gates out of three {wins}.

C — Margin also tracks local text composition. Downweighting uncertain corrections could explain apparent mixture gains. This comparison does not isolate uncertainty causally.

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
            freeze="e17306086d5ecf831ce15f5afb2e9f9bb99fb8c3",
            sha256={f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},
        ),
        indent=2,
    )
)
print(report)
