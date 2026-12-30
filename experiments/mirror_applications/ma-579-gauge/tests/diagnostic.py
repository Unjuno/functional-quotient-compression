"""Post hoc test minima only. Never used for deployment."""

import bench as b, torch, json
from pathlib import Path

rows = []
for seed in [579011, 579012, 579013]:
    a, d = b.train(seed)
    h = (b.rand(16, 16) @ a).relu()
    signs = torch.sign(b.rand(17, 32))
    x = (b.rand(1024, 16) @ a).relu()
    for k, rs in [
        (
            "angle",
            [
                b.rotation(signs[0], t.expand(16))
                for t in torch.linspace(-0.785, 0.785, 17)
            ],
        ),
        ("sign", [b.rotation(s, torch.zeros(16)) for s in signs]),
    ]:

        def errors(z):
            out = []
            for r in rs:
                i, s = b.quant(r.T @ d, 4, 0)
                out.append(
                    float(
                        (b.infer(z, r, i * s, 4) - z @ d).square().mean()
                        / (z @ d).square().mean()
                    )
                )
            return torch.tensor(out)

        test = errors(x)
        rows.append([seed, k, float(test[errors(h).argmin()]), float(test.min())])
print(rows)
Path("DIAGNOSTIC.json").write_text(json.dumps(rows, indent=2))
