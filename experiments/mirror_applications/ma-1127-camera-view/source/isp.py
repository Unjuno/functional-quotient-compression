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


class Model(nn.Module):
    def __init__(self, m, n):
        super().__init__()
        self.m = m
        self.first = nn.Linear(4, 16)
        self.last = nn.Linear(16, 3)
        if m in ["view", "add", "gain"]:
            self.code = nn.Parameter(t.zeros(n, 8))

    def forward(self, x, i):
        h = self.first(x)
        if hasattr(self, "code"):
            a, b = h.chunk(2, -1)
            q = self.code[i]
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


def fit(model, frames, names, train, steps, adapt=False):
    xs = []
    ys = []
    ids = []
    for k in train:
        x, y = pairs(frames[k])
        xs.append(x.reshape(-1, 4))
        ys.append(y.reshape(-1, 3))
        ids.append(t.full((xs[-1].size(0),), names.index(k)))
    x, y, i = map(t.cat, [xs, ys, ids])
    opt = t.optim.Adam([model.code] if adapt else model.parameters(), lr=0.01)
    for _ in range(steps):
        j = t.randint(len(x), (512,))
        opt.zero_grad()
        loss = (model(x[j], i[j]) - y[j]).square().mean()
        loss.backward()
        opt.step()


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


def run(seed, m, meta, frames, target):
    t.manual_seed(seed)
    names = sorted(meta)
    train = [n for n in names if n != target]
    model = Model(m, len(names))
    start = clock()
    if m != "private":
        fit(model, frames, names, train, 300)
    pre = clock() - start
    start = clock()
    if m != "none":
        t.manual_seed(seed + 10)
        fit(model, {target: frames[target][:4]}, names, [target], 100, m != "private")
    enroll = clock() - start
    buf = io.BytesIO()
    t.save((m, meta, names, model.state_dict()), buf)
    blob = buf.getvalue()
    buf.seek(0)
    op, info, keys, state = t.load(buf, weights_only=True)
    assert info == meta
    out = Model(op, len(keys))
    out.load_state_dict(state)
    x, y = pairs(frames[target][4:])
    i = keys.index(target)
    with t.no_grad():
        a = out(x, i)
        assert t.equal(a, model(x, i))
        start = clock()
        for _ in range(50):
            out(x, i)
        wall = (clock() - start) / (50 * len(x))
        f, b, s, u = metrics(a, y)
    return dict(
        seed=seed,
        method=m,
        target=target,
        test=len(x),
        forward=f,
        inverse=b,
        ssim_f=s,
        ssim_i=u,
        bytes=len(blob),
        train_s=pre,
        enroll_s=enroll,
        pair_s=wall,
        updates=(300 if m != "private" else 0) + (100 if m != "none" else 0),
        batch=512,
        linear_macs=2048 * 112,
        sha256=hashlib.sha256(blob).hexdigest(),
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    fresh = mode == "fresh"
    meta, frames = load(fresh)
    print(meta, {k: len(v) for k, v in frames.items()})
    rows = []
    for seed in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]:
        for m in ["view", "add", "gain", "none", "private"]:
            rows.append(
                run(seed, m, meta, frames, "NIKON D90" if fresh else "NIKON D40")
            )
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if fresh:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in ["view", "add", "gain", "none", "private"]:
        print(
            m,
            *[
                round(mean(x[k] for x in rows if x["method"] == m), 7)
                for k in ["forward", "inverse", "ssim_f", "ssim_i", "bytes", "pair_s"]
            ],
        )
