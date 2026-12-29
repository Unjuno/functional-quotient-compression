"""Post-hoc replay. Run in MA-205 root. No changes to training."""

from pathlib import Path
import json, numpy as np

for i, m in [(204, "conflict"), (205, "orthogonal")]:
    root = Path(f"../ma-{i}-continual")
    src = (root / "source/train.py").read_text()
    src = (
        src[: src.index("    for m in [")]
        + f'    for m in ["{m}"]:\n'
        + src[src.index("        mode = {") :]
    )
    mark = 'base.copy_(before - correct(d, rows, m == "orthogonal"))'
    src = src.replace(
        mark,
        mark
        + """
                        shift=base-before
                        linear=float(rows.mean(0)@shift.flatten())
                        quadratic=float((bank[:,:,0]@shift).square().mean())
                        change=float(t.stack([(rotate(bank[k,:,0]@base,ps[k])-bank[k,:,1]).square().mean() for k in range(j)]).mean()-t.stack(oldloss).mean())
                        stats.append([linear,quadratic,change])""",
    )
    stats = []
    env = dict(__name__="diagnostic", stats=stats)
    exec(src, env)
    for r in json.loads((root / "runs/fresh.json").read_text()):
        if r["kind"] == "aligned" and r["mode"] == m:
            assert next(env["run"](r["seed"], "aligned", False))["sha"] == r["sha"]
    a, b, c = np.array(stats).T
    print(
        m,
        len(c),
        int((c > 1e-8).sum()),
        a.mean(),
        b.mean(),
        c.mean(),
        abs(c - a - b).max(),
    )
