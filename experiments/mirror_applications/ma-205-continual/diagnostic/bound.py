from pathlib import Path
import json

src = Path("source/train.py").read_text()
src = (
    src[: src.index("    for m in [")]
    + '    for m in ["conflict","orthogonal","extra"]:\n'
    + src[src.index("        mode = {") :]
)
mark = 'base.copy_(before - correct(d, rows, m == "orthogonal"))'
patched = src.replace(
    mark,
    mark
    + """
                        if m=="conflict":
                            shift=base-before
                            slope=rows.mean(0)@shift.flatten()
                            curvature=(bank[:,:,0]@shift).square().mean()
                            scale=(-slope/curvature.clamp_min(1e-30)).clamp(0,1)
                            blocked.append(float(scale)==0)
                            base.copy_(before+scale*shift)""",
)
out = []
for code in (src, patched):
    blocked = []
    env = dict(__name__="diagnostic", blocked=blocked)
    exec(code, env)
    for seed in range(205111, 205114):
        blocked.clear()
        for r in env["run"](seed, "aligned", False):
            if code == patched:
                r.update(
                    mode="bounded", blocked=sum(blocked), extra_macs=480 * 64 * 1024
                )
            out.append(r)
            print(seed, r["mode"], r["nmse"], r["forget"], sum(blocked))
            if code == patched:
                break
Path("diagnostic/bounded.json").write_text(json.dumps(out, indent=2))
