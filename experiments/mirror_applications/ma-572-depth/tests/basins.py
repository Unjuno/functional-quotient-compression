"""Additional diagnostic on unchanged fits. No changes to gate."""

import inspect, bench, json
from pathlib import Path

source = inspect.getsource(bench.run)
cut = source.index("        ts = []")
exec(
    source[:cut]
    + """
        if m not in ('none','mirror','fullinit'):continue
        a,bidx=torch.triu_indices(8,8,offset=1)
        z=c.reshape(8,16,32)
        valid=(d<=1e-5).reshape(8,16)
        pairs=valid[a]&valid[bidx]
        collisions=(z[a]-z[bidx]).abs().amax(-1)<=.001
        early=solve(m,p,0,True)[0]
        yield dict(seed=seed,mode=m,valid=int(pairs.sum()),collisions=int((collisions & pairs).sum()),early=float((early.argmax(1)==y).float().mean()),clean=float((clean.argmax(1)==y).float().mean()))
""",
    vars(bench),
)
rows = [r for seed in [572011, 572012, 572013] for r in bench.run(seed, "aligned")]
Path("BASINS.json").write_text(json.dumps(rows, indent=2))
print(rows)
