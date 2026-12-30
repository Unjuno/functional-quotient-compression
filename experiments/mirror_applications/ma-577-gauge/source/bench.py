import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
bits = [2, 3, 4, 8]
rand = torch.randn


def rotation(sign, a):
    h = torch.ones(1, 1)
    for _ in range(5):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    h = h * sign[:, None] / 32**0.5
    x, y = h[:, ::2], h[:, 1::2]
    c, s = a.cos(), a.sin()
    return torch.stack([x * c + y * s, y * c - x * s], 2).reshape(32, 32)


def quant(x, b, dim):
    k = 2 ** (b - 1) - 1
    s = x.abs().amax(dim, keepdim=True).clamp_min(1e-9) / k
    return (x / s).round().clamp(-k, k), s


def infer(h, r, w, b):
    z = h if r is None else h @ r
    i, s = quant(z, b, 1)
    return (i * s) @ w


def train(seed):
    torch.manual_seed(seed)
    x = rand(512, 16)
    y = (x @ rand(16, 32) / 4).relu() @ rand(32, 16) / 5
    a, d = [(rand(i, j) / i**0.5).requires_grad_() for i, j in [(16, 32), (32, 16)]]
    opt = torch.optim.Adam([a, d], lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        loss = ((x @ a).relu() @ d - y).square().mean()
        loss.backward()
        opt.step()
    return a.detach(), d.detach()


def calibrate(m, h, d, sign):
    target = h @ d

    def score(a, bs):
        r = rotation(sign, a)
        loss = 0
        for b in bs:
            i, s = quant(r.T @ d, b, 0)
            loss += float((infer(h, r, i * s, b) - target).square().mean())
        return loss

    def fit(bs):
        a = torch.zeros(16)
        for step in [0.25, 0.1]:
            for j in range(16):
                v = torch.eye(16)[j] * step
                a = min([a, a + v, a - v], key=lambda z: score(z, bs))
        return a

    if m in ("identity", "random"):
        return torch.empty(0)
    if m == "independent":
        return torch.stack([fit([b]) for b in bits])
    a = fit(bits) if m != "tiny" else torch.zeros(16)
    if m == "common":
        return a
    offsets = torch.stack(
        [
            min(torch.linspace(-0.4, 0.4, 17), key=lambda t: score(a + t, [b]))
            for b in bits
        ]
    )
    return offsets if m == "tiny" else torch.cat([a, offsets])


def angles(m, p, n):
    if m in ("identity", "random"):
        return torch.zeros(16)
    if m == "independent":
        return p.reshape(-1, 16)[n]
    if m == "common":
        return p
    return p[n].expand(16) if m == "tiny" else p[:16] + p[16 + n]


def pack(m, a, d, sign, p, bs):
    ix = [bits.index(b) for b in bs]
    if m in ("independent", "tiny"):
        p = p[ix]
    if m == "mirror":
        p = torch.cat([p[:16], p[16:][ix]])
    raw = (
        json.dumps([m, bs, p.numel(), 16, 32, 16]).encode().ljust(128)
        + a.numpy().tobytes()
    )
    if m != "identity":
        raw += np.packbits((sign > 0).numpy()).tobytes()
    raw += p.numpy().tobytes()
    for j, b in enumerate(bs):
        w = d if m == "identity" else rotation(sign, angles(m, p, j)).T @ d
        i, s = quant(w, b, 0)
        raw += (
            s.numpy().tobytes()
            + np.packbits(
                ((i.numpy().astype(int) + 2 ** (b - 1))[..., None] >> np.arange(b)) & 1
            ).tobytes()
        )
    return raw


def load(raw):
    m, bs, k, *_ = json.loads(raw[:128])
    a = torch.tensor(np.frombuffer(raw, "f", 512, 128)).reshape(16, 32)
    raw = raw[2176:]
    if m != "identity":
        sign = torch.tensor(np.unpackbits(np.frombuffer(raw, "u1", 4))).float() * 2 - 1
        raw = raw[4:]
    p = torch.tensor(np.frombuffer(raw, "f", k))
    raw = raw[k * 4 :]
    bank = {}
    for j, b in enumerate(bs):
        s = torch.tensor(np.frombuffer(raw, "f", 16))
        i = np.unpackbits(np.frombuffer(raw, "u1", 64 * b, 64)).reshape(-1, b) @ (
            1 << np.arange(b)
        )
        w = (torch.tensor(i).reshape(32, 16) - 2 ** (b - 1)) * s
        bank[b] = (None if m == "identity" else rotation(sign, angles(m, p, j)), w, b)
        raw = raw[64 + 64 * b :]
    assert not raw
    return a, bank


def run(seed, kind):
    a, d = train(seed)
    sign = torch.sign(rand(32))
    h = (rand(128, 16) @ a).relu()
    x = rand(1024, 16) + (kind == "stress")
    target = (x @ a).relu() @ d
    for m in ["identity", "random", "common", "mirror", "independent", "tiny"]:
        start = time.perf_counter()
        p = calibrate(m, h, d, sign)
        elapsed = time.perf_counter() - start
        raw = pack(m, a, d, sign, p, bits)
        base, bank = load(raw)
        errs = []
        sizes = []
        times = []
        for b in bits:
            single = pack(m, a, d, sign, p, [b])
            sizes.append(len(single))
            torch.testing.assert_close(bank[b], load(single)[1][b])

            def predict():
                return infer((x @ base).relu(), *bank[b])

            errs.append(
                float((predict() - target).square().mean() / target.square().mean())
            )
            ts = []
            for _ in range(7):
                start = time.perf_counter()
                predict()
                ts.append(time.perf_counter() - start)
            times.append(statistics.median(ts))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=statistics.mean(errs),
            curve=errs,
            model=len(raw),
            singles=sizes,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.mean(times),
            seconds=times,
            search_s=elapsed,
            mac=1024 + 1024 * (m != "identity"),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "stress")
        for r in run(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
