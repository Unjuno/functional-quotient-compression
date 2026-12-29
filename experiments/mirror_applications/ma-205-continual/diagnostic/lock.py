from pathlib import Path
import json, statistics

src = Path("source/train.py").read_text()
src = (
    src[: src.index("    for m in [")]
    + '    for m in ["lock"]:\n'
    + src[src.index("        mode = {") :]
)
env = dict(__name__="diagnostic")
exec(src, env)
rows = [next(env["run"](seed, "aligned", False)) for seed in range(205111, 205114)]
Path("diagnostic/lock.json").write_text(json.dumps(rows, indent=2))
rows += json.loads(Path("diagnostic/bounded.json").read_text())
for m in sorted({r["mode"] for r in rows}):
    print(
        m,
        *[
            statistics.mean(r[k] for r in rows if r["mode"] == m)
            for k in ["nmse", "forget", "train_s", "model", "replay_bytes"]
        ],
    )
