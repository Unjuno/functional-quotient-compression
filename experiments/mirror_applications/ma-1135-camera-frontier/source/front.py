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
    out = Net(m)
    i = 256
    for a in out.state_dict().values():
        a.copy_(
            t.from_numpy(np.frombuffer(b, "<f4", a.numel(), i).copy().reshape(a.shape))
        )
        i += 4 * a.numel()
    assert i == len(b) and sorted(info) == sorted(meta)
    return out, len(b), hashlib.sha256(b).hexdigest()


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.width = 3 if m == "plain" else 8 if m in ["scene", "local"] else 5
        self.h = nn.Linear(self.width, 16)
        self.y = nn.Linear(16, 3)
        if m in ["view", "full", "tile"]:
            self.code = nn.Parameter(t.zeros(4, 16 if m == "full" else 2))
        if m == "view":
            self.basis = nn.Parameter(t.randn(2, 16) * 0.1)

    def forward(self, x, i):
        h = self.h(x)
        if hasattr(self, "code"):
            v = self.code
            if self.m == "view":
                v = v @ self.basis
            if self.m == "tile":
                v = v.repeat(1, 8)
            h = h + v[i]
        return self.y(h.tanh()).sigmoid()


def features(m, d, e, j):
    x, y = d.unbind(1)
    f = [x]
    if m != "plain":
        f.append(
            ((e.log2() - e.new_tensor([8, -7])) / 4)[:, None, None].expand(
                -1, 32, 32, -1
            )
        )
    if m == "scene":
        f.append(x.mean((1, 2), keepdim=True).expand_as(x))
    if m == "local":
        a = x.reshape(-1, 4, 8, 4, 8, 3)
        f.append(a.mean((2, 4), keepdim=True).expand_as(a).reshape_as(x))
    return t.cat(f, -1).flatten(0, 2), t.full((len(x) * 1024,), j), y.flatten(0, 2)


def fit(net, batch, steps, adapt, seed):
    x, i, y = batch
    t.manual_seed(seed)
    opt = t.optim.Adam([net.code] if adapt else net.parameters(), lr=0.01)
    for _ in range(steps):
        idx = t.randint(len(i), (512,))
        net.zero_grad()
        (net(x[idx], i[idx]) - y[idx]).square().mean().backward()
        opt.step()


def run(seed, m, meta, e, frames, target):
    t.manual_seed(seed)
    net = Net(m)
    names = sorted(meta)
    j = names.index(target)
    src = [features(m, frames[k], e[k], names.index(k)) for k in names if k != target]
    d = frames[target]
    ex = e[target]
    start = clock()
    if m != "private":
        fit(net, tuple(map(t.cat, zip(*src))), 400, False, seed + 1)
    adapt = hasattr(net, "code")
    if adapt or m == "private":
        fit(net, features(m, d[:4], ex[:4], j), 150, adapt, seed + 2)
    elapsed = clock() - start
    start = clock()
    out, size, h = codec(net, meta)
    cold = clock() - start
    with t.no_grad():
        x, i, y = features(m, d[4:], ex[4:], j)
        assert t.equal(net(x, i), out(x, i))
        times = []
        for _ in range(5):
            start = clock()
            for _ in range(10):
                x, i, y = features(m, d[4:], ex[4:], j)
                pred = out(x, i)
            times.append((clock() - start) / 10 / (len(d) - 4))
        wall = sorted(times)[2]
        psnr = float(
            (-10 * (pred - y).square().reshape(-1, 3072).mean(1).log10()).mean()
        )
        de = float((lab(pred) - lab(y)).norm(dim=1).mean())
        steps = 400 * (m != "private") + 150 * (adapt or m == "private")
        return dict(
            seed=seed,
            method=m,
            psnr=psnr,
            deltaE=de,
            bytes=size,
            input_bytes=1 if m == "plain" else 9,
            fit_s=elapsed,
            cold_s=cold,
            image_s=wall,
            fps=1 / wall,
            updates=steps,
            cells=steps * 512,
            macs_image=1024 * (net.width + 3) * 16,
            extra_macs_batch=128 if m == "view" else 0,
            source=0 if m == "private" else sum(len(a[1]) for a in src) // 1024,
            enroll=4 if adapt or m == "private" else 0,
            test=len(d) - 4,
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    fresh = mode == "fresh"
    meta, e, frames = load(fresh)
    target = "SM-G935F" if fresh else "NIKON D90"
    methods = ["plain", "exif", "scene", "local", "full", "tile", "view", "private"]
    rows = [
        run(s, m, meta, e, frames, target)
        for s in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]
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
                round(mean(r[k] for r in rows if r["method"] == m), 7)
                for k in ["psnr", "deltaE", "bytes", "image_s"]
            ],
        )
