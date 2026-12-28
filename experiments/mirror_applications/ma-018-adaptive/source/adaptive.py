from roles import Net, t
import json, csv, sys, hashlib, time
from pathlib import Path


def decompose(x, y, weighted):
    w = t.linalg.lstsq(x.double(), (y - x).double(), driver="gelsd").solution
    r = t.linalg.qr(x.double(), mode="r").R if weighted else t.eye(16, dtype=t.double)
    u, s, v = t.linalg.svd(r @ w)
    return t.linalg.solve(r, u).float(), s.float(), v.float()


def ranks(s):
    a = t.zeros_like(s[:, :4])
    a.view(-1)[s[:, :4].flatten().topk(18).indices] = 1
    return a.sum(1).int().tolist()


def encode(m, model, ds, rs):
    p = [model.router, model.keys, model.a, model.b]
    for (u, s, v), k in zip(ds, rs):
        p.extend([u[:, :k] * s[:k], v[:k]])
    return (
        m.encode().ljust(32)
        + bytes(rs)
        + b"".join(z.detach().numpy().astype("<f4").tobytes() for z in p)
    )


def decode(blob):
    m = blob[:32].strip().decode()
    rs = blob[32:41]
    net = Net("full" if m == "full" else "tie", 0)
    a = t.frombuffer(bytearray(blob[41:]), dtype=t.float32)

    def take(n, d):
        nonlocal a
        z = a[: n * d].reshape(n, d)
        a = a[n * d :]
        return z

    net.router = take(4, 2)
    net.keys = take(2, 4)
    net.a.data.copy_(take(net.a.numel() // 16, 16).reshape_as(net.a))
    net.b.data.copy_(take(net.b.numel() // 32, 32).reshape_as(net.b))
    pairs = [(take(16, k), take(k, 16)) for k in rs]
    assert not len(a)
    return net, pairs


@t.no_grad()
def world(seed, kind):
    base = Net("tie", seed)
    teacher = Net("full", seed + 100)
    if kind == "aligned":
        for i, k in enumerate(t.tensor([0, 0, 0, 1, 2, 3, 4, 4, 4])[t.randperm(9)]):
            teacher.a[4 * i : 4 * i + 4] = base.a
            w = t.eye(16) + 0.15 * t.randn(16, k) @ t.randn(k, 16)
            teacher.b[4 * i : 4 * i + 4] = w @ base.b

    def sample(n):
        x = t.randn(9 * n, 16)
        r = t.randn(9 * n, 4)
        j = t.arange(9).repeat_interleave(n)
        inputs = (x, r, j // 3, j % 3)
        return inputs, teacher(*inputs)

    inputs, y = sample(256)
    test, target = sample(512)
    for m in ["tie", "full", "uniform2", "uniform4", "svd", "permuted", "mirror"]:
        start = time.perf_counter()
        rs = [0] * 9
        ds = []
        net = teacher if m == "full" else base
        if m not in ["full", "tie"]:
            ds = [
                decompose(x, z, m != "svd")
                for x, z in zip(base(*inputs).chunk(9), y.chunk(9))
            ]
            rs = ranks(t.stack([d[1] for d in ds]))
            if m.startswith("uniform"):
                rs = [int(m[-1])] * 9
            if m == "permuted":
                rs = rs[1:] + rs[:1]
        blob = encode(m, net, ds, rs)
        fit = time.perf_counter() - start
        q, pairs = decode(blob)
        assert t.equal(net(*test), q(*test))
        start = time.perf_counter()
        out = t.cat([x + x @ a @ b for x, (a, b) in zip(q(*test).chunk(9), pairs)])
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            mse=float((target - out).square().mean()),
            bytes=len(blob),
            rank="-".join(map(str, rs)),
            macs=1040 + 32 * sum(rs) / 9,
            fit_s=fit,
            eval_s=wall,
            updates=0,
            calibration=2304,
            sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = []
    for seed in [18000] if stage == "development" else [18011, 18012, 18013]:
        for kind in ["aligned", "private"]:
            for r in world(seed, kind):
                rows.append(r)
                print(kind, r["mode"], r["mse"], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
