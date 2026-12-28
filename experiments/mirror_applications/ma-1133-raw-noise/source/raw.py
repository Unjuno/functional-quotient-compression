from pathlib import Path
import numpy as np, torch as t, json, csv, sys, hashlib, struct
from time import perf_counter as clock
from statistics import mean

t.set_num_threads(1)
nn = t.nn
cams = ["GP", "IP", "N6"]


def read(n):
    b = Path("data", n.split("/")[-1]).read_bytes()
    r = struct.unpack_from("<I", b, 160)[0]
    i = (r - 256) // 2
    return t.tensor(
        np.frombuffer(b, "<f4", offset=184).reshape(256, r).T[i : i + 256].copy()
    )


def features(x):
    p = t.stack(
        [x[i : i + 252, j : j + 252] for i in (0, 2, 4) for j in (0, 2, 4)], -1
    ).reshape(-1, 9)
    return t.cat([p, p.std(1, keepdim=True)], 1)


def data(fresh):
    groups = [[], []]
    for i, n in json.load(open("paths.json")).items():
        i = int(i)
        g = i >= 84
        if g and (i >= 100) != fresh:
            continue
        _, scene, cam, iso, *_ = n.split("/")[3].split("_")
        assert (
            (int(scene) <= 3 and int(iso) != 400)
            if not g
            else (not fresh or (int(scene) >= 6 and int(iso) == 400))
        )
        x = features(read(n.replace("_GT_", "_NOISY_")))
        y = read(n)[2:-2, 2:-2].flatten().clip(0, 1)
        groups[g].append(
            (
                x,
                y,
                t.full_like(y, cams.index(cam), dtype=t.long),
                t.full_like(y, float(np.log2(int(iso) / 100))),
            )
        )
    return [tuple(map(t.cat, zip(*p))) for p in groups]


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m in ["mean", "noisy"]:
            return
        self.first = nn.Linear(11, 16)
        self.last = nn.Linear(16, 1)
        if m == "view":
            self.profile = nn.Parameter(t.randn(3, 1) * 0.1)
            self.basis = nn.Parameter(t.randn(1, 8) * 0.1)
        if m in ["private", "bias"]:
            self.code = nn.Parameter(t.zeros(3, 8 if m == "private" else 4))

    def forward(self, x, i, s):
        if self.m == "mean":
            return x[:, :9].mean(1)
        if self.m == "noisy":
            return x[:, 4]
        h = self.first(t.cat([x, s[:, None]], 1))
        if self.m != "noise":
            c = (self.profile @ self.basis if self.m == "view" else self.code)[i]
            q = c if self.m == "bias" else c[:, :4] + s[:, None] * c[:, 4:]
            h = t.cat([h[:, :4] + q, h[:, 4:]], 1)
        return x[:, 4] + self.last(h.tanh()).flatten()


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


def run(seed, m, train, test):
    t.manual_seed(seed)
    net = Model(m)
    t.manual_seed(seed + 1)
    x, y, i, s = train
    neural = m not in ["mean", "noisy"]
    start = clock()
    if neural:
        opt = t.optim.Adam(net.parameters(), lr=0.003)
        for _ in range(500):
            j = t.randint(len(y), (512,))
            opt.zero_grad()
            (net(x[j], i[j], s[j]) - y[j]).square().mean().backward()
            opt.step()
    fit = clock() - start
    out, size, h = codec(net, cams)
    x, y, i, s = test
    with t.no_grad():
        assert t.equal(net(x, i, s), out(x, i, s))
        start = clock()
        for _ in range(5):
            a = out(x, i, s).clip(0, 1)
        wall = (clock() - start) / 5 / (len(y) / 252**2)
        err = a - y
        psnr = -10 * err.square().reshape(-1, 252**2).mean(1).log10()
        return dict(
            seed=seed,
            method=m,
            psnr=float(psnr.mean()),
            per_capture=" ".join(map(str, psnr.tolist())),
            dark_std=float(err[y < 0.1].std()),
            light_std=float(err[y >= 0.1].std()),
            bias=float(err.mean()),
            bytes=size,
            input_bytes=5,
            fit_s=fit,
            crop_s=wall,
            updates=500 if neural else 0,
            examples=256000 if neural else 0,
            macs_pixel=(192 + (4 if m in ["view", "private"] else 0)) if neural else 0,
            profile_macs_batch=24 if m == "view" else 0,
            test=len(psnr),
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    d = data(mode == "fresh")
    methods = ["view", "noise", "private", "bias", "noisy", "mean"]
    rows = [
        run(s, m, *d)
        for s in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]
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
                for k in ["psnr", "dark_std", "light_std", "bytes", "crop_s"]
            ],
        )
