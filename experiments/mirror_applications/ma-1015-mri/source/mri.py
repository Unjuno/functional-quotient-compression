import torch as t, numpy as np, time, json, sys, csv, copy, hashlib
from pathlib import Path
from prior import Prior, sens, phantom

t.set_num_threads(1)
modes = ["zero", "shared", "gain", "film", "private", "mirror"]


def fft(x):
    return t.fft.fft2(x, norm="ortho")


def combine(k, s):
    return (s.conj() * t.fft.ifft2(k, norm="ortho")).sum(1)


def cases(seed, site, n, s):
    x = t.stack([phantom(seed + i, site > 0) for i in range(n)])
    x = t.complex(x[:, 0], x[:, 1])
    rng = np.random.default_rng(seed)
    mask = t.zeros(n, 1, 1, 32, dtype=t.bool)
    mask[:, :, :, [0, 1, 30, 31]] = True
    hold = t.zeros_like(mask)
    for i in range(n):
        j = rng.choice(np.arange(2, 30), 4, replace=False)
        mask[i, :, :, j] = True
        hold[i, :, :, j[0]] = True
    return x, fft(s * x[:, None]) * mask, mask, hold


def reconstruct(net, m, c, s, k, mask):
    x = combine(k, s)
    if m == "zero":
        return x, k
    z = net(t.stack([x.real, x.imag], 1), c, m)
    a = fft(s * t.complex(z[:, 0], z[:, 1])[:, None])
    out = t.where(mask, k, a)
    return combine(out, s), out


def score(a, x):
    a = a.abs()
    x = x.abs()

    def pool(v):
        return t.nn.functional.avg_pool2d(v, 7, stride=1)

    u = pool(a)
    v = pool(x)
    ss = ((2 * u * v + 0.0001) * (2 * (pool(a * x) - u * v) + 0.0009)) / (
        (u * u + v * v + 0.0001) * (pool(a * a + x * x) - u * u - v * v + 0.0009)
    )
    return float((-10 * ((a - x) ** 2).mean((1, 2)).log10()).mean()), float(ss.mean())


def train(seed):
    t.manual_seed(seed)
    net = Prior()
    s = sens(0)
    x, k, mask, _ = cases(seed, 0, 32, s)
    opt = t.optim.Adam(net.parameters(), lr=0.003)
    for _ in range(80):
        y, _ = reconstruct(net, "shared", None, s, k, mask)
        loss = (x - y).abs().square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def adapt(net, m, s, data):
    net = copy.deepcopy(net).requires_grad_(m == "private")
    c = None
    if m in ["gain", "film", "mirror"]:
        c = t.zeros(8 if m == "film" else 2, requires_grad=True)
    if c is not None or m == "private":
        _, k, mask, hold = data
        tr = mask & ~hold
        opt = t.optim.Adam(net.parameters() if c is None else [c], lr=0.003)
        for _ in range(32):
            _, z = reconstruct(net, m, c, s, k * tr, tr)
            loss = ((z - k) * hold).abs().square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, c


def pack(m, items, ss):
    b = json.dumps([m, 32, 3, 8, 4]).encode().ljust(128) + ss.numpy().tobytes()
    for net, c in [] if m == "zero" else items if m == "private" else items[:1]:
        for p in net.parameters():
            b += p.detach().numpy().tobytes()
    for _, c in items:
        if c is not None:
            b += c.detach().numpy().tobytes()
    return b


def decode(b):
    m = json.loads(b[:128])[0]
    i = 128 + 3 * 2 * 1024 * 8
    ss = t.frombuffer(bytearray(b[128:i]), dtype=t.complex64).view(3, 2, 32, 32)
    nets = []
    if m != "zero":
        for _ in range(3 if m == "private" else 1):
            net = Prior().requires_grad_(False)
            for p in net.parameters():
                j = i + 4 * p.numel()
                p.copy_(t.frombuffer(bytearray(b[i:j]), dtype=t.float32).view_as(p))
                i = j
            nets.append(net)
    codes = (
        t.frombuffer(bytearray(b[i:]), dtype=t.float32).reshape(3, -1)
        if i < len(b)
        else [None] * 3
    )
    return [
        (nets[j % len(nets)] if nets else None, m, codes[j], ss[j]) for j in range(3)
    ]


def run(stage):
    rows = []
    for seed in [1015] if stage == "development" else [101501, 101502, 101503]:
        start = time.perf_counter()
        net = train(seed * 1000)
        ft = time.perf_counter() - start
        ss = t.stack([sens(j) for j in [1, 2, 3]])
        cal = [cases(seed * 1000 + 100 * j, j, 4, s) for j, s in enumerate(ss, 1)]
        test = [
            cases(seed * 1000 + 100 * j + 20, j, 12, s) for j, s in enumerate(ss, 1)
        ]
        for m in modes:
            start = time.perf_counter()
            items = [adapt(net, m, s, a) for s, a in zip(ss, cal)]
            fit = time.perf_counter() - start
            b = pack(m, items, ss)
            args = decode(b)
            with t.no_grad():
                for j, (x, k, mask, _) in enumerate(test):
                    y, z = reconstruct(*args[j], k, mask)
                    assert t.equal(
                        y, reconstruct(items[j][0], m, items[j][1], ss[j], k, mask)[0]
                    )
                    start = time.perf_counter()
                    for _ in range(20):
                        reconstruct(*args[j], k, mask)
                    us = (time.perf_counter() - start) * 1e6 / 240
                    psnr, ssim = score(y, x)
                    rows.append(
                        dict(
                            seed=seed,
                            site=j + 1,
                            mode=m,
                            bytes=len(b),
                            psnr=psnr,
                            ssim=ssim,
                            dc=float((z * mask - k).norm() / k.norm()),
                            reencoded_dc=float(
                                (fft(y[:, None] * ss[j]) * mask - k).norm() / k.norm()
                            ),
                            source_s=ft if m != "zero" else 0,
                            calibration_s=fit,
                            source_updates=80 if m != "zero" else 0,
                            site_updates=0 if m in ["zero", "shared"] else 32,
                            test=12,
                            us=us,
                            mac=0 if m == "zero" else 516096,
                            sha256=hashlib.sha256(b).hexdigest(),
                        )
                    )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            np.mean(
                [
                    [
                        v[h]
                        for h in [
                            "bytes",
                            "psnr",
                            "ssim",
                            "dc",
                            "reencoded_dc",
                            "calibration_s",
                            "us",
                        ]
                    ]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            )
            .round(6)
            .tolist(),
        )


if __name__ == "__main__":
    run(sys.argv[1])
