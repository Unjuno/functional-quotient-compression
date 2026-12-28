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


def grid(n):
    return t.cartesian_prod(*[t.linspace(-1, 1, n)] * 2)


def tiles(x):
    return x.reshape(-1, 4, 8, 4, 8, 3).transpose(2, 3).reshape(-1, 16, 64, 3)


class Local(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.r = {"full": 12, "global": 12, "rank4": 4}.get(m, 2)
        self.hidden = nn.Linear(8, 16)
        self.head = nn.Linear(16, self.r)
        if self.r < 12:
            self.basis = nn.Linear(self.r, 12)
        if m in ["view", "random"]:
            self.extra = nn.Linear(16, 12)
        self.register_buffer("pos", grid(4))

    def encode(self, x):
        a = x.mean(2)
        g = a.mean(1, keepdim=True)
        f = t.cat([a, g.expand_as(a), self.pos.expand(len(a), -1, -1)], -1)
        if self.m == "global":
            f = f.mean(1, keepdim=True)
        h = self.hidden(f).tanh()
        z = self.head(h)
        if not hasattr(self, "extra"):
            return [z]
        idx = (a.mean(-1) - g.mean(-1)).abs().argmax(1)
        if self.m == "random":
            idx = (g[:, 0, 0] * 100003).long() % 16
        return [z, idx.byte(), self.extra(h[t.arange(len(h)), idx])]

    def apply_codes(self, x, c):
        z = c[0]
        p = self.basis(z) if self.r < 12 else z
        if len(c) > 1:
            p = p.clone()
            p[t.arange(len(p)), c[1].long()] += c[2]
        u = x + x @ p[..., :9].reshape(*p.shape[:2], 3, 3)
        return (u + p[..., None, 9:] * u * (1 - u)).clamp(0, 1)

    def forward(self, x):
        return self.apply_codes(x, self.encode(x))


def packet(c):
    arrays = [a[0].contiguous().numpy() for a in c]
    b = b"".join(a.tobytes() for a in arrays)
    k = 0
    for a in arrays:
        assert np.array_equal(a, np.frombuffer(b, a.dtype, a.size, k).reshape(a.shape))
        k += a.nbytes
    return len(b)


def run(seed, m, meta, d, test):
    t.manual_seed(seed)
    net = Local(m)
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    t.manual_seed(seed + 1)
    x, y = [tiles(a) for a in d.unbind(1)]
    start = clock()
    for _ in range(400):
        i = t.randint(len(d), (4,))
        opt.zero_grad()
        (net(x[i]) - y[i]).square().mean().backward()
        opt.step()
    fit = clock() - start
    buf = io.BytesIO()
    t.save((m, meta, net.state_dict()), buf)
    blob = buf.getvalue()
    buf.seek(0)
    op, info, state = t.load(buf, weights_only=True)
    assert info == meta
    out = Local(op)
    out.load_state_dict(state)
    a, b = test.unbind(1)
    v = 1 - 0.3 * grid(32).square().sum(-1).reshape(32, 32, 1)
    q = tiles(t.cat([a, (a * v * 0.5).clip(0, 1), (a * v * 2).clip(0, 1)]))
    with t.no_grad():
        assert t.equal(net(q), out(q))
        size = packet(out.encode(q))
        start = clock()
        for _ in range(40):
            pred = out(q)
        wall = (clock() - start) / 40 / len(q)
        psnr = -10 * (pred - tiles(b).repeat(3, 1, 1, 1)).square().mean(
            (1, 2, 3)
        ).log10().reshape(3, -1)
    macs = (
        (1 if m == "global" else 16)
        * (128 + 16 * net.r + (net.r * 12 if net.r < 12 else 0))
        + (192 if hasattr(net, "extra") else 0)
        + 1024 * 9
    )
    return dict(
        seed=seed,
        method=m,
        clean=float(psnr[0].mean()),
        stress=float(psnr[1:].mean()),
        dark=float(psnr[1].mean()),
        bright=float(psnr[2].mean()),
        bytes=len(blob),
        control_bits=size * 8,
        fit_s=fit,
        image_s=wall,
        macs=macs,
        updates=400,
        examples=1600,
        train=len(d),
        test=len(test),
        sha256=hashlib.sha256(blob).hexdigest(),
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    fresh = mode == "fresh"
    meta, _, frames = load(fresh)
    test = frames.pop("NIKON D90" if fresh else "NIKON D40")
    methods = ["view", "random", "rank2", "rank4", "full", "global"]
    rows = [
        run(seed, m, meta, t.cat(list(frames.values())), test)
        for seed in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]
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
                for k in [
                    "clean",
                    "stress",
                    "dark",
                    "bright",
                    "bytes",
                    "control_bits",
                    "image_s",
                ]
            ],
        )
