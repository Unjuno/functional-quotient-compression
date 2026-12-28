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
    hashes = {}
    for cam, scene, b, white, r, s in records(fresh):
        for n in [r, s, str(Path(r).parent / "metadata.pt")]:
            hashes[n] = hashlib.sha256((root / n).read_bytes()).hexdigest()
        meta[cam] = (b.hex(), white)
        raw = tifffile.imread(root / r).astype("f") / white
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
    return meta, {k: t.stack(v) for k, v in frames.items()}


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


def edit(x, j, k):
    center = [0, 0.5, x.mean(-1, keepdim=True)][j]
    return (x + k * (x - center)).clip(0, 1)


class Stage(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.layers = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 3))
                for _ in range(3)
            ]
        )
        if m in ["view", "two"]:
            r = 1 if m == "view" else 2
            self.camera = nn.Parameter(t.randn(4, r) * 0.1)
            self.basis = nn.Parameter(t.randn(r, 9) * 0.1)
        if m in ["full", "reuse"]:
            self.table = nn.Parameter(t.zeros(4, 3 if m == "full" else 1, 3))

    def forward(self, x, i, k):
        if hasattr(self, "camera"):
            v = (self.camera @ self.basis).reshape(4, 3, 3)
        elif hasattr(self, "table"):
            v = self.table.expand(4, 3, 3)
        else:
            v = x.new_zeros(4, 3, 3)
        for j, l in enumerate(self.layers):
            x = edit(x + l(x) + v[i, j], j, k[..., j : j + 1])
        return x


def codec(net, meta):
    h = json.dumps([net.m, meta]).encode()
    assert len(h) <= 256
    b = h.ljust(256) + b"".join(
        a.numpy().astype("<f4").tobytes() for a in net.state_dict().values()
    )
    m, info = json.loads(b[:256])
    out = Stage(m)
    i = 256
    for a in out.state_dict().values():
        a.copy_(
            t.from_numpy(np.frombuffer(b, "<f4", a.numel(), i).copy().reshape(a.shape))
        )
        i += 4 * a.numel()
    assert i == len(b) and sorted(info) == sorted(meta)
    return out, len(b), hashlib.sha256(b).hexdigest()


def split(frames, fresh):
    train = []
    test = []
    for i, name in enumerate(sorted(frames)):
        a = frames[name]
        end = int(0.7 * len(a))
        cut = end if fresh else len(a) // 2
        for rows, g in [(train, a[:cut]), (test, a[cut:] if fresh else a[cut:end])]:
            x, y = g.unbind(1)
            rows.append(
                (x.reshape(-1, 3), y.reshape(-1, 3), t.full((len(g) * 1024,), i))
            )
    return [tuple(map(t.cat, zip(*rows))) for rows in [train, test]]


def knobs(i, choice):
    k = (i % 3 + 1 + ((choice - 1).clamp_min(0) // 2)) % 3
    return (
        nn.functional.one_hot(k, 3)
        * t.where(choice == 0, 0.0, t.where(choice % 2 == 0, 0.2, -0.2))[:, None]
    )


def target(y, k):
    for j in range(3):
        y = edit(y, j, k[:, j : j + 1])
    return y


def run(seed, m, meta, train, test):
    t.manual_seed(seed)
    net = Stage(m)
    opt = t.optim.Adam(net.parameters(), lr=0.01)
    t.manual_seed(seed + 1)
    x, y, i = train
    start = clock()
    for _ in range(500):
        idx = t.randint(len(i), (512,))
        k = knobs(i[idx], t.randint(5, (512,)))
        opt.zero_grad()
        (net(x[idx], i[idx], k) - target(y[idx], k)).square().mean().backward()
        opt.step()
    elapsed = clock() - start
    out, size, h = codec(net, meta)
    x, y, i = test
    with t.no_grad():
        k = nn.functional.one_hot(i % 3, 3) * 0.2
        assert t.equal(net(x, i, k), out(x, i, k))
        a = out(x, i, k * 0)
        start = clock()
        for _ in range(20):
            p = out(x, i, k)
        wall = (clock() - start) / 20 / (len(i) / 1024)
        e = t.cat([p, out(x, i, -k)])
        ref = t.cat([target(y, k), target(y, -k)])
        return dict(
            seed=seed,
            method=m,
            neutral=float((lab(a) - lab(y)).norm(dim=1).mean()),
            edited=float((lab(e) - lab(ref)).norm(dim=1).mean()),
            response=float(
                ((e - a.repeat(2, 1)) - (ref - y.repeat(2, 1))).abs().mean()
            ),
            bytes=size,
            knob_bytes=k[0].numpy().nbytes,
            train_s=elapsed,
            image_s=wall,
            macs=1024 * 216 + dict(view=36, two=72).get(m, 0),
            updates=500,
            examples=256000,
            train=len(train[2]) // 1024,
            test=len(i) // 1024,
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    meta, frames = load(True)
    print({k: len(v) for k, v in frames.items()})
    data = split(frames, mode == "fresh")
    methods = ["view", "two", "reuse", "full", "shared"]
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
                for k in ["neutral", "edited", "response", "bytes", "image_s"]
            ],
        )
