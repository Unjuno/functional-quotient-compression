from fetch import root, records
import numpy as np, tifffile, torch as t, json, sys, csv, hashlib, io
from pathlib import Path
from time import perf_counter as clock
from statistics import mean

t.set_num_threads(1)
nn = t.nn


def load(fresh):
    meta = {}
    frames = {}
    exif = {}
    hashes = {}
    for cam, scene, b, white, black, r, s in records(fresh):
        from fractions import Fraction

        side = str(Path(r).parent / "extra.yml")
        d = dict(
            line.split(": ", 1)
            for line in (root / side).read_text().splitlines()
            if ": " in line
        )
        exif.setdefault(cam, []).append(
            [float(d["iso_sensitivity"]), float(Fraction(d["exposure_time"]))]
        )
        for n in [r, s, side, str(Path(r).parent / "metadata.pt")]:
            hashes[n] = hashlib.sha256((root / n).read_bytes()).hexdigest()
        meta[cam] = (b.hex(), white, black)
        raw = (tifffile.imread(root / r).astype("f") - black) / (white - black)
        rgb = tifffile.imread(root / s).astype("f") / 255
        cells = raw.reshape(256, 2, 256, 2).transpose(0, 2, 1, 3).reshape(256, 256, 4)
        linear = np.stack(
            [cells[..., np.array(list(b)) == i].mean(-1) for i in range(3)], -1
        )

        def pool(x):
            return t.tensor(
                x.reshape(32, -1, 32, x.shape[0] // 32, 3).mean((1, 3))
            ).clip(0, 1)

        frames.setdefault(cam, []).append(t.stack([pool(linear), pool(rgb)]))
    Path("runs/" + sys.argv[1] + "hash.json").write_text(json.dumps(hashes, indent=2))
    return (
        meta,
        {k: t.tensor(v) for k, v in exif.items()},
        {k: t.stack(v) for k, v in frames.items()},
    )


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


def codec(net, meta):
    h = json.dumps([net.m, meta]).encode()
    assert len(h) <= 256
    b = h.ljust(256) + b"".join(
        a.numpy().astype("<f4").tobytes() for a in net.state_dict().values()
    )
    m, info = json.loads(b[:256])
    out = Model(m)
    i = 256
    for a in out.state_dict().values():
        a.copy_(
            t.from_numpy(np.frombuffer(b, "<f4", a.numel(), i).copy().reshape(a.shape))
        )
        i += 4 * a.numel()
    assert i == len(b) and sorted(info) == sorted(meta)
    return out, len(b), hashlib.sha256(b).hexdigest()


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(10, 24), nn.Tanh(), nn.Linear(24, 3), nn.Sigmoid()
                )
                for _ in range(2 if m == "independent" else 1)
            ]
        )
        self.code = nn.Parameter(
            t.randn(6 if m in ["independent", "separate"] else 3, 4) * 0.1
        )

    def forward(self, x, i, e, d):
        c = self.code[i + 3 * d] if len(self.code) == 6 else self.code[i]
        if self.m == "signed" and d:
            c = -c
        return self.layers[d if len(self.layers) == 2 else 0](
            t.cat([x, e, t.full_like(x[:, :1], 2 * d - 1), c], 1)
        )


def split(frames, exif, fresh):
    parts = [[], []]
    for j, k in enumerate(sorted(frames)):
        n = len(frames[k])
        b = int(n * 0.7)
        a = b if fresh else n // 2
        for p, s in zip(parts, [slice(0, a), slice(a, None if fresh else b)]):
            x, y = frames[k][s].unbind(1)
            e = (exif[k][s].log2() - t.tensor([8, -7])) / 4
            p.append(
                (
                    x.reshape(-1, 3),
                    y.reshape(-1, 3),
                    t.full((len(x) * 1024,), j),
                    e.repeat_interleave(1024, 0),
                )
            )
    return [tuple(map(t.cat, zip(*p))) for p in parts]


def clip8(x):
    return (x * 2).clip(0, 1).mul(255).round() / 510


def psnr(x, y):
    return float((-10 * (x - y).square().reshape(-1, 3072).mean(1).log10()).mean())


def run(seed, m, meta, train, test):
    t.manual_seed(seed)
    net = Model(m)
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    t.manual_seed(seed + 1)
    start = clock()
    for _ in range(500):
        idx = t.randint(len(train[0]), (256,))
        x, y, i, e = [a[idx] for a in train]
        f = net(x, i, e, 0)
        r = net(y, i, e, 1)
        loss = (f - y).square().mean() + (r - x).square().mean()
        if m == "cycle":
            loss += 0.25 * (
                (net(f, i, e, 1) - x).square().mean()
                + (net(r, i, e, 0) - y).square().mean()
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    elapsed = clock() - start
    model, size, h = codec(net, meta)
    x, y, i, e = test
    with t.no_grad():
        start = clock()
        for _ in range(20):
            f = model(x, i, e, 0)
            r = model(y, i, e, 1)
        wall = (clock() - start) / 20 / (len(i) / 1024)
        assert t.equal(f, net(x, i, e, 0)) and t.equal(r, net(y, i, e, 1))
        raw = float((model(f, i, e, 1) - x).abs().mean())
        rgb = float((model(r, i, e, 0) - y).abs().mean())
        return dict(
            seed=seed,
            method=m,
            forward=psnr(f, y),
            inverse=psnr(r, x),
            deltaE=float((lab(f) - lab(y)).norm(dim=1).mean()),
            cycle=(raw + rgb) / 2,
            raw=raw,
            rgb=rgb,
            clipped=float((model(clip8(f), i, e, 1) - x).abs().mean()),
            bytes=size,
            input_bytes=9,
            pair_s=wall,
            train_s=elapsed,
            updates=500,
            paired_cells=128000,
            train_forwards=4 if m == "cycle" else 2,
            pair_macs=1024 * 2 * 312,
            train=len(train[0]) // 1024,
            test=len(i) // 1024,
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    meta, e, frames = load(True)
    data = split(frames, e, mode == "fresh")
    methods = ["signed", "unsigned", "separate", "independent", "cycle"]
    rows = [
        run(seed, m, meta, *data)
        for seed in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]
        for m in methods
    ]
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in methods:
        print(
            m,
            *[
                round(mean(r[k] for r in rows if r["method"] == m), 7)
                for k in [
                    "forward",
                    "inverse",
                    "deltaE",
                    "cycle",
                    "raw",
                    "clipped",
                    "bytes",
                    "pair_s",
                ]
            ],
        )
