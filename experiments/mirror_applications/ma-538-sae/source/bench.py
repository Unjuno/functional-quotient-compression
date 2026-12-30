import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch


def sae(h, n):
    enc = torch.nn.Linear(32, n)
    dec = torch.nn.Linear(n, 32, bias=False)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=0.02)
    for _ in range(250):
        opt.zero_grad()
        z = enc(h).relu()
        loss = (dec(z) - h).square().mean() + 0.001 * z.mean()
        loss.backward()
        opt.step()
    return torch.nn.functional.normalize(dec.weight.detach().T, dim=1), (
        enc(h).detach() > 0
    ).float().mean(0)


from pathlib import Path

torch.set_num_threads(1)
unit = torch.nn.functional.normalize


def pack(m, k, d, i, g):
    b = (
        json.dumps([m, len(k), 32, 48, 3, 0.65, 20]).encode().ljust(128)
        + k.numpy().tobytes()
    )
    v = (d[i] * g[:, :, None]).sum(1)
    if m == "direct":
        return b + v.numpy().tobytes()
    if m == "int8":
        s = v.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        return b + s.numpy().tobytes() + (v / s).round().numpy().astype("i1").tobytes()
    return (
        b
        + d.numpy().tobytes()
        + i.numpy().astype("u1").tobytes()
        + g.numpy().astype("f2" if m == "half" else "f").tobytes()
    )


def load(b):
    m, n, w, h, r, t, beta = json.loads(b[:128])
    pos = 128

    def read(a, c, typ="f"):
        nonlocal pos
        v = torch.tensor(np.frombuffer(b, typ, a * c, pos)).reshape(a, c)
        pos += a * c * np.dtype(typ).itemsize
        return v

    k = read(n, w)
    if m == "direct":
        p = [read(n, w)]
    elif m == "int8":
        p = [read(n, 1), read(n, w, "i1")]
    else:
        p = [
            read(h, w),
            read(n, r, "u1").long(),
            read(n, r, "f2" if m == "half" else "f"),
        ]
    assert pos == len(b)
    return m, k, p, t, beta


def predict(q, bank):
    m, k, p, t, beta = bank
    scores = q @ k.T
    best, j = scores.max(1)
    accept = best >= t if m != "open" else best >= -1
    if m == "direct":
        v = p[0][j]
    elif m == "int8":
        v = p[0][j] * p[1][j]
    else:
        d, i, g = p
        if m == "soft":
            v = (scores * beta).softmax(1) @ (d[i] * g[:, :, None]).sum(1)
        else:
            v = (d[i[j]] * g[j, :, None]).sum(1)
    return v * accept[:, None], accept, j


def run(seed, kind):
    torch.manual_seed(seed)
    d, _ = sae(torch.randn(512, 32), 48)
    k = unit(torch.randn(256, 32))
    i = torch.rand(256, 48).topk(3).indices
    g = torch.randn(256, 3)
    target = (d[i] * g[:, :, None]).sum(1).repeat(4, 1)
    q = unit(
        torch.cat(
            [
                k.repeat(4, 1)
                + torch.randn(1024, 32) * (0.12 if kind == "aligned" else 0.21),
                torch.randn(1024, 32),
            ]
        )
    )
    for m in ["direct", "int8", "mirror", "half", "soft", "open"]:
        raw = pack(m, k, d, i, g)
        bank = load(raw)
        pred, a, j = predict(q, bank)
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict(q, bank)
            times.append(time.perf_counter() - start)
        hit = j[:1024] == torch.arange(1024) % 256
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(
                (pred[:1024] - target).square().mean() / target.square().mean()
            ),
            recall=float((a[:1024] & hit).float().mean()),
            wrong=float((a[:1024] & ~hit).float().mean()),
            false=float(a[1024:].float().mean()),
            null_energy=float(pred[1024:].square().mean() / target.square().mean()),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            search_mac=8192,
            value_mult=dict(direct=0, int8=32, soft=8192 + 12).get(m, 96),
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
