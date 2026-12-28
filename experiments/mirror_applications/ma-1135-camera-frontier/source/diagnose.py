"""Post hoc fixed basis control, same state billing and initialization."""

import front as f
from pathlib import Path
import json

base = f.Net


class Fixed(base):
    def __init__(self, m):
        super().__init__(m)
        self.basis.requires_grad_(False)


f.Net = Fixed
f.sys.argv = ["diagnose", "diagnostic"]
meta, e, frames = f.load(True)
rows = [f.run(s, "view", meta, e, frames, "SM-G935F") for s in [113501, 113502, 113503]]
Path("runs/fixed.json").write_text(json.dumps(rows, indent=2))
for k in ["bytes", "psnr", "deltaE"]:
    print(k, f.mean(r[k] for r in rows))
