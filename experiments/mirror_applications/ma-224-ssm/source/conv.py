import torch as t, json, sys, time, csv, hashlib, numpy as np
from pathlib import Path

t.set_num_threads(1)


def orbit(w):
    return t.stack([w.rot90(i, (-2, -1)) for i in range(4)])


def export(m, w):
    a = w if m == "full" else w[:1]
    code = b""
    if m in ("mirror", "cache", "global", "sign"):
        bank = orbit(w[0]) if m != "sign" else t.stack([w[0], -w[0]])
        dist = (w[:, None] - bank).square().sum((3, 4, 5))
        if m == "global":
            dist = dist.sum(-1, keepdim=True)
        code = dist.argmin(1).byte().numpy().tobytes()
    return (
        json.dumps([m, list(a.shape), len(code)]).encode().ljust(128)
        + a.numpy().tobytes()
        + code
    )


def load(buf):
    m, sh, n = json.loads(buf[:128])
    w = t.from_numpy(np.frombuffer(buf, "<f4", np.prod(sh), 128).copy()).reshape(sh)
    code = (
        t.from_numpy(np.frombuffer(buf, "u1", n, len(buf) - n).copy())
        .long()
        .reshape(4, -1)
    )

    def expand():
        if m == "full":
            return w
        if m == "tied":
            return w.expand(4, -1, -1, -1, -1)
        if m == "sign":
            return w * (1 - 2 * code.float())[:, :, None, None, None]
        b = orbit(w[0])
        return b if m == "c4" else b[code, t.arange(16)]

    cache = expand() if m == "cache" else None

    def forward(x):
        if m == "tied":
            return t.nn.functional.conv2d(x, w[0])[:, None].expand(-1, 4, -1, -1, -1)
        k = cache if cache is not None else expand()
        return t.nn.functional.conv2d(x, k.flatten(0, 1)).unflatten(1, (4, 16))

    return forward, 0 if cache is None else cache.numel() * 4


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(4, 16, 8, 3, 3) / 72**0.5
    turns = t.randint(4, (4, 16))
    turns[0] = 0
    if kind == "aligned":
        w = orbit(w[0])[turns, t.arange(16)]
    x = t.randn(16, 8, 32, 32)
    for m in ("full", "tied", "c4", "global", "sign", "mirror", "cache"):
        buf = export(m, w)
        f, cache = load(buf)
        y = f(x)
        if m == "full":
            target = y
        t.testing.assert_close(y, load(bytes(bytearray(buf)))[0](x), rtol=0, atol=0)
        start = time.perf_counter()
        for _ in range(30):
            f(x)
        wall = (time.perf_counter() - start) / 30
        err = (y - target).square().sum((0, 2, 3, 4)) / target.square().sum(
            (0, 2, 3, 4)
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=float(err.mean()),
            model=len(buf),
            cache=cache,
            eval_s=wall,
            output_Bps=y.numel() * 4 / wall,
            dense_macs=y.numel() * 72 // (4 if m == "tied" else 1),
            updates=0,
            sha=hashlib.sha256(buf).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "private")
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
