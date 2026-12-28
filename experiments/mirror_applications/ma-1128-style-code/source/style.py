from pathlib import Path
from PIL import Image
import torch as t, numpy as np, json, sys, csv, hashlib
from time import perf_counter as clock
from statistics import mean

t.set_num_threads(1)
nn = t.nn


def load(n):
    rows = json.loads(Path("data/pairs.json").read_text())[:n]
    images = []
    for row in rows:
        pair = []
        for k in ["iphone", "android"]:
            with Image.open("data/" + row[k] + ".jpg") as im:
                pair.append(
                    np.array(im.convert("RGB").resize((8, 8), Image.Resampling.BOX))
                )
        images.append(pair)
    return t.tensor(np.array(images)).float().reshape(n, 2, 64, 3) / 255


def lab(x):
    v = t.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    a = (
        v
        @ t.tensor(
            [
                [0.4124564, 0.2126729, 0.0193339],
                [0.3575761, 0.7151522, 0.119192],
                [0.1804375, 0.072175, 0.9503041],
            ]
        )
        / t.tensor([0.95047, 1.0, 1.08883])
    )
    x, y, z = t.where(
        a > (6 / 29) ** 3, a ** (1 / 3), a / (3 * (6 / 29) ** 2) + 4 / 29
    ).unbind(-1)
    return t.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], -1)


def inputs(x):
    return t.cat([x, x.mean(1, keepdim=True).expand_as(x)], -1)


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m not in ["identity", "offset"]:
            self.layer = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 3))
            self.code = nn.Parameter(t.randn(4 if m == "separate" else 2, 4) * 0.1)
        elif m == "offset":
            self.register_buffer("delta", t.zeros(3))

    def forward(self, x, i, j):
        rgb = x[..., :3]
        if self.m == "identity":
            return rgb
        if self.m == "offset":
            return (rgb + self.delta).clip(0, 1)
        c = self.code[j]
        if self.m == "view":
            c = c - self.code[i]
        if self.m == "separate":
            c = c + self.code[i + 2]
        return (rgb + self.layer(t.cat([x, c], -1))).clip(0, 1)


def combos(i):
    return [(0, 0), (1, 1), (1 - i, i)]


def train(m, d, i, seed):
    t.manual_seed(seed)
    net = Net(m)
    if m == "offset":
        net.delta.copy_((d[:, 1 - i] - d[:, i]).mean((0, 1)))
    if m in ["identity", "offset"]:
        return net
    pairs = combos(i)
    x = t.cat([inputs(d[:, a]) for a, b in pairs]).reshape(-1, 6)
    y = t.cat([d[:, b] for a, b in pairs]).reshape(-1, 3)
    ids = t.tensor(pairs).repeat_interleave(len(d) * 64, 0)
    t.manual_seed(seed + 1)
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(250):
        k = t.randint(len(x), (256,))
        loss = (net(x[k], *ids[k].T) - y[k]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def codec(net, i):
    header = json.dumps(
        dict(mode=net.m, devices=["iPhone14ProMax", "Pixel6Pro"], source=i, grid=8)
    ).encode()
    b = header.ljust(128) + b"".join(
        x.numpy().astype("<f4").tobytes() for x in net.state_dict().values()
    )
    info = json.loads(b[:128])
    out = Net(info["mode"])
    k = 128
    for a in out.state_dict().values():
        a.copy_(
            t.from_numpy(np.frombuffer(b, "<f4", a.numel(), k).copy().reshape(a.shape))
        )
        k += 4 * a.numel()
    assert k == len(b)
    return out, len(b), hashlib.sha256(b).hexdigest()


def trial(m, d, test, i, seed):
    start = clock()
    net = train(m, d, i, seed)
    fit = clock() - start
    start = clock()
    out, size, h = codec(net, i)
    cold = clock() - start
    x = inputs(test[:, i])
    y = test[:, 1 - i]
    src = t.full(x.shape[:-1], i)
    with t.no_grad():
        assert t.equal(out(x, src, 1 - src), net(x, src, 1 - src))
        start = clock()
        for _ in range(100):
            a = out(x, src, 1 - src)
        wall = (clock() - start) / 100 / len(x)
        de = (lab(a) - lab(y)).norm(dim=-1).mean(1)
        neural = m not in ["identity", "offset"]
        return dict(
            seed=seed,
            method=m,
            source=i,
            deltaE=float(de.mean()),
            psnr=float((-10 * (a - y).square().mean((1, 2)).log10()).mean()),
            bytes=size,
            train_s=fit,
            cold_s=cold,
            image_s=wall,
            updates=250 if neural else 0,
            batch=256 if neural else 0,
            linear_macs=64 * 208 if neural else 0,
            train=len(d),
            test=len(test),
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    fresh = mode == "fresh"
    n = 44 if fresh else 36
    d = load(60 if fresh else 44)
    methods = ["view", "target", "separate", "identity", "offset"]
    rows = [
        trial(m, d[:n], d[n:], i, s)
        for s in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]
        for i in range(2)
        for m in methods
    ]
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if fresh:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in methods:
        print(
            m,
            *[
                round(
                    mean(r[k] for r in rows if r["method"] == m and r["source"] == i), 7
                )
                for i in range(2)
                for k in ["deltaE", "psnr", "bytes", "image_s"]
            ],
        )
