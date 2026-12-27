import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from panel95 import panel, root
from safetensors.torch import load, save


def read(name, test):
    stage = "fresh" if test else "dev"
    info = json.loads(Path("runs/" + stage + ".json").read_text())[name]
    a = [r for r in panel(test) if r["Satellite"] == name[-3:]]
    assert [r["Chip"] for r in a] == info["chips"]
    x = np.load(root / (stage + "95" + name + ".npy"))
    assert hashlib.sha256(x.tobytes()).hexdigest() == info["sha"]
    return (
        torch.tensor(x),
        torch.tensor([(int(r["month"]) - 1) // 3 for r in a]),
        torch.tensor([float(r["GPP"]) for r in a]),
        [r["SITE_ID"] for r in a],
    )


def forward(k, p, x, q):
    z = (x - p["mu"]) / p["std"]
    if k == "wrong":
        q = (q + 2) % 4
    if k in ["view", "wrong", "gate"]:
        a = p["m"][q]
        v = z.reshape(len(z), -1, 2)
        if k == "gate":
            z = (v * (1 + a[:, :, None])).flatten(1)
        else:
            l, r = v.unbind(2)
            c, s = a.cos(), a.sin()
            z = torch.stack([l * c - r * s, l * s + r * c], 2).flatten(1)
    y = z @ p["w"] + p["b"]
    if k == "bias":
        y += p["m"][q]
    if k == "lora":
        y += (z @ p["u"]) * p["scale"]
    return y


def main(test):
    torch.set_num_threads(1)
    rows = []
    for src, dst in [("S30", "L30"), ("L30", "S30")]:
        for k in ["prithvi", "dofa"]:
            x, q, g, train = read(k + src, False)
            z, r, t, sites = read(k + dst, True) if test else (x, q, g, train)
            if test:
                assert not set(train) & set(sites)
            cut = g.median()
            y = (g > cut).float()
            for seed in [95, 195, 295] if test else [95]:
                native = None

                def init(seed=seed, x=x):
                    torch.manual_seed(seed)
                    return {"w": torch.randn(x.shape[1]) * 0.01, "b": torch.zeros(1)}

                for m in ["native", "bias", "gate", "view", "wrong", "lora"] + (
                    ["substitute"] if test and k == "dofa" else []
                ):
                    inp = z
                    if m == "substitute":
                        inp = read("substitute" + dst, True)[0]
                        p = native
                    elif m != "wrong":
                        p = init()
                        if m == "bias":
                            p["m"] = torch.zeros(4)
                        if m in ["view", "gate"]:
                            p["m"] = torch.zeros(4, x.shape[1] // 2)
                        if m == "lora":
                            p.update(u=torch.zeros(x.shape[1]), scale=torch.ones(1))
                            p["w"] = native["w"].detach().clone()
                        opt = torch.optim.AdamW(
                            [
                                v.requires_grad_()
                                for n, v in p.items()
                                if not (n == "w" and m == "lora")
                            ],
                            lr=0.003,
                        )
                        p.update(
                            mu=x.mean(0),
                            std=x.std(0).clamp_min(1e-5),
                            cut=cut.reshape(1),
                        )
                        start = time.perf_counter()
                        for _ in range(100):
                            opt.zero_grad()
                            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                                forward(m, p, x, q), y
                            )
                            loss.backward()
                            opt.step()
                        fit = time.perf_counter() - start
                        if m == "native":
                            native = p
                    with torch.no_grad():
                        b = save(
                            p,
                            metadata={
                                "spec": json.dumps(
                                    [src, dst, k, m, "quarter zero based; logit >0"]
                                )
                            },
                        )
                        d = load(b)
                        v = forward(m, d, inp, r)
                        assert torch.equal(v, forward(m, p, inp, r))
                        start = time.perf_counter()
                        for _ in range(100):
                            forward(m, d, inp, r)
                        rows.append(
                            {
                                "src": src,
                                "dst": dst,
                                "k": k,
                                "m": m,
                                "seed": seed,
                                "cut": cut.item(),
                                "head": len(b),
                                "fit": fit if m not in ("wrong", "substitute") else 0,
                                "wall": (time.perf_counter() - start) / 100,
                                "sites": sites,
                                "y": (t > cut).int().tolist(),
                                "pred": (v > 0).int().tolist(),
                            }
                        )
    Path("runs/" + ("fresh" if test else "dev") + "-heads.json").write_text(
        json.dumps(rows)
    )


if __name__ == "__main__":
    main(sys.argv[1] == "fresh")
