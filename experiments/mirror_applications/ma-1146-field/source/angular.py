from room import (
    load,
    split,
    codec,
    render,
    metrics,
    db,
    Path,
    mean,
    clock,
    np,
    sys,
    json,
    csv,
)
import torch as t

t.set_num_threads(1)
nn = t.nn


def bands(x):
    return db(x)[:, :4096].reshape(-1, 128, 32).mean(2).astype("f")


def coords(a, ch):
    r = np.deg2rad(a.astype(float))
    return t.tensor(
        np.stack([np.cos(r), np.sin(r), r * 0 + ch / 3], 1), dtype=t.float32
    )


class Field(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.h = nn.Linear(3, 16)
        self.y = nn.Linear(16, 128)

    def forward(self, x, c):
        h = self.h(x).reshape(-1, 4, 4)
        q = c[..., None]
        if self.m == "view":
            a, b = h.chunk(2, -1)
            h = t.cat([a * q.cos() - b * q.sin(), a * q.sin() + b * q.cos()], -1)
        if self.m == "add":
            h = h + q
        if self.m == "gain":
            h = h * (1 + q)
        return 10 * self.y(h.flatten(1).tanh())


def source():
    rows = []
    for i, n in enumerate(["e1b", "e1c", "e2a"]):
        for ch in range(3):
            a, x = load(n, ch)
            rows.append((coords(a, ch), t.tensor(bands(x)), t.full((len(a),), i)))
    return tuple(map(t.cat, zip(*rows)))


def learn(m, seed, src, a, x, phase):
    t.manual_seed(seed)
    net = Field(m)
    start = clock()
    if m != "local":
        z, y, i = src
        c = nn.Parameter(t.zeros(3, 4))
        opt = t.optim.Adam([*net.parameters(), c], lr=0.01)
        for _ in range(400):
            opt.zero_grad()
            (net(z, c[i]) - y).square().mean().backward()
            opt.step()
    pre = clock() - start
    start = clock()
    c = nn.Parameter(t.zeros(1, 4))
    if m != "base":
        opt = t.optim.Adam(net.parameters() if m == "local" else [c], lr=0.01)
        z, y = coords(a, 0), t.tensor(bands(x))
        for _ in range(150):
            net.zero_grad()
            opt.zero_grad()
            (net(z, c) - y).square().mean().backward()
            opt.step()
    return (
        [phase]
        + [v.numpy() for v in net.state_dict().values()]
        + ([c.detach().numpy()] if m in ["view", "gain", "add"] else []),
        pre,
        clock() - start,
    )


def decoder(m, s):
    if m in ["nearest", "interp"]:
        return lambda q: render(m, s, q)
    phase = np.exp(1j * s[0])
    if m != "mean":
        net = Field(m)
        for v, a in zip(net.state_dict().values(), s[1:5]):
            v.copy_(t.tensor(a))
        c = t.tensor(s[5]) if len(s) > 5 else t.zeros(1, 4)

    @t.no_grad()
    def predict(q):
        d = (
            np.tile(s[1], (len(q), 1))
            if m == "mean"
            else net(coords(q, 3), c).numpy().repeat(32, 1)
        )
        if d.shape[1] == 4096:
            d = np.pad(d, ((0, 0), (0, 1)), mode="edge")
        return np.fft.irfft(phase * 10 ** (d / 20))

    return predict


def run(seed, name):
    src = source()
    phase = np.angle(np.fft.rfft(load("e2a")[1][0])).astype("f")
    angles, x = load(name)
    a, y = load(name, 3)
    assert len(a) == 9 and np.array_equal(a, angles)
    j, k = split(seed)
    for m in ["view", "gain", "add", "base", "local", "mean", "nearest", "interp"]:
        neural = m not in ["nearest", "interp", "mean"]
        if neural:
            s, pre, adapt = learn(m, seed, src, a[j], x[j], phase)
        else:
            pre = 0
            start = clock()
            s = [phase, db(x[j]).mean(0).astype("f")] if m == "mean" else [a[j], x[j]]
            adapt = clock() - start
        op, out, size, _, h = codec(m, s)
        f = decoder(op, out)
        np.testing.assert_allclose(f(a[k]), decoder(m, s)(a[k]), atol=1e-6)
        start = clock()
        for _ in range(20):
            pred = f(a[k])
        wall = (clock() - start) / 120
        yield dict(
            seed=seed,
            method=m,
            **metrics(pred, y[k]),
            bytes=size,
            room_bytes=16
            if len(s) == 6
            else 0
            if m == "base"
            else size - 256 - (s[0].nbytes if m in ["local", "mean"] else 0),
            enroll_input_bytes=0 if m == "base" else 98310,
            pre_s=pre,
            adapt_s=adapt,
            render_s=wall,
            linear_macs=2096 if neural else 0,
            ifft=int(m not in ["nearest", "interp"]),
            updates=(400 if neural and m != "local" else 0)
            + (150 if neural and m != "base" else 0),
            train=0 if not neural or m == "local" else len(src[0]),
            test=6,
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = [
        r
        for seed in json.loads(Path("PROTOCOL.json").read_text())[mode][
            "worlds_or_seeds"
        ]
        for r in run(seed, "jr1" if mode == "fresh" else "ofc")
    ]
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in sorted(set(r["method"] for r in rows)):
        print(
            m,
            *[
                round(mean(r[k] for r in rows if r["method"] == m), 6)
                for k in ["lsd", "wave", "rt60", "bytes", "room_bytes", "render_s"]
            ],
        )
