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


class Model(nn.Module):
    disable = False

    def __init__(self, m, n):
        super().__init__()
        self.m = m
        self.enc = nn.Sequential(nn.Linear(2, 8), nn.Tanh())
        self.bias = nn.Linear(8, 16)
        self.first = nn.Linear(4, 16)
        self.last = nn.Linear(16, 3)
        if m in ["view", "add", "gain"]:
            self.code = nn.Linear(8, 8)

    def forward(self, x, i):
        f = self.enc((i.log2() - i.new_tensor([8, -7])) / 4)
        h = self.first(x) + self.bias(f)
        if hasattr(self, "code"):
            a, b = h.chunk(2, -1)
            q = self.code(f) if not self.disable else t.zeros_like(f)
            if self.m == "view":
                h = t.cat([a * q.cos() - b * q.sin(), a * q.sin() + b * q.cos()], -1)
            elif self.m == "gain":
                h = h * (1 + t.cat([q, q], -1))
            else:
                h = h + t.cat([q, q], -1)
        return self.last(h.tanh()).sigmoid()


def pairs(x):
    a, b = x.unbind(1)
    return t.stack(
        [
            t.cat([a, t.zeros_like(a[..., :1])], -1),
            t.cat([b, t.ones_like(b[..., :1])], -1),
        ],
        1,
    ), x.flip(1)


def metrics(a, b):
    dims = (2, 3)
    u, v = a.mean(dims, True), b.mean(dims, True)
    s = (
        (2 * u * v + 0.0001)
        / (u * u + v * v + 0.0001)
        * (2 * ((a - u) * (b - v)).mean(dims, True) + 0.0009)
        / (((a - u) ** 2 + (b - v) ** 2).mean(dims, True) + 0.0009)
    )
    return (-10 * (a - b).square().mean((2, 3, 4)).clamp_min(1e-12).log10()).mean(
        0
    ).tolist() + s.mean((0, 2, 3, 4)).tolist()


def split(fresh, exif, frames):
    target = "SM-G935F" if fresh else "NIKON D40"
    names = sorted(set(frames) - {target})
    e = t.cat([exif[n] for n in names])
    keep = (
        ~t.isin(exif[target][:, 1], e[:, 1])
        if fresh
        else t.ones(len(exif[target]), dtype=t.bool)
    )
    if fresh:
        assert not t.isin(exif[target][:, 0], e[:, 0]).any()
    x, y = pairs(t.cat([frames[n] for n in names]))
    return (
        x.flatten(0, -2),
        y.flatten(0, -2),
        e.repeat_interleave(2048, 0),
        *pairs(frames[target][keep]),
        exif[target][keep, None, None, None, :],
    )


def run(seed, m, meta, data):
    x, y, e, a, b, q = data
    t.manual_seed(seed)
    net = Model(m, 0)
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    t.manual_seed(seed + 1)
    start = clock()
    for _ in range(400):
        j = t.randint(len(x), (512,))
        opt.zero_grad()
        (net(x[j], e[j]) - y[j]).square().mean().backward()
        opt.step()
    elapsed = clock() - start
    buf = io.BytesIO()
    t.save((m, meta, net.state_dict()), buf)
    blob = buf.getvalue()
    buf.seek(0)
    mode, labels, state = t.load(buf, weights_only=True)
    out = Model(mode, 0)
    out.load_state_dict(state)
    with t.no_grad():
        assert labels == meta and t.equal(net(a, q), out(a, q))
        for disabled in [False, True] if m == "view" else [False]:
            out.disable = disabled
            start = clock()
            for _ in range(50):
                pred = out(a, q)
            wall = (clock() - start) / 50 / len(a)
            f, r, s, u = metrics(pred, b)
            yield dict(
                seed=seed,
                method="ablated" if disabled else m,
                forward=f,
                inverse=r,
                ssim_f=s,
                ssim_i=u,
                bytes=len(blob),
                query_bytes=q[0].numel() * q.element_size(),
                pair_s=wall,
                train_s=elapsed,
                updates=400,
                batch=512,
                test=len(a),
                train=len(x) // 2048,
                macs=2048 * 112 + 144 + (64 if m != "base" and not disabled else 0),
                sha256=hashlib.sha256(blob).hexdigest(),
            )


if __name__ == "__main__":
    mode = sys.argv[1]
    fresh = mode == "fresh"
    meta, e, frames = load(fresh)
    data = split(fresh, e, frames)
    print(data[-1].reshape(-1, 2))
    rows = []
    for seed in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]:
        for m in ["base", "view", "add", "gain"]:
            rows.extend(run(seed, m, meta, data))
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if fresh:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in ["view", "add", "gain", "base", "ablated"]:
        print(
            m,
            *[
                round(mean(x[k] for x in rows if x["method"] == m), 7)
                for k in ["forward", "inverse", "ssim_f", "ssim_i", "bytes", "pair_s"]
            ],
        )
