import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def select(b, j):
    return b[:, (torch.arange(4) + j) % 12]


def update(w, g, q):
    return w - 0.2 * (q @ (q.mT @ g) if q is not None else g)


def run(seed, kind):
    torch.manual_seed(seed)
    b = torch.linalg.qr(rand(48, 12)).Q
    bank = (
        torch.stack([select(b, j) for j in range(12)])
        if kind == "aligned"
        else torch.linalg.qr(rand(12, 48, 4)).Q
    )
    pooled = torch.linalg.svd(
        bank.transpose(0, 1).reshape(48, -1), full_matrices=False
    ).U
    x = rand(96, 24, 48)
    z = rand(96, 256, 48)
    t = bank.repeat_interleave(8, 0) @ rand(96, 4, 16)
    y = x @ t
    target = z @ t
    for m, q0 in zip(
        ["full", "independent", "pooled", "mirror", "wrong", "wide"],
        [None, bank, pooled[:, :4], b, b, pooled[:, :12]],
    ):
        geometry = pack(q0) + bytes(4) if q0 is not None else b""
        if geometry:
            (q0,) = load(geometry[:-4])
        start = time.perf_counter()
        q = (
            torch.stack([select(q0, j // 8 + 6 * (m == "wrong")) for j in range(96)])
            if m in ("mirror", "wrong")
            else q0.repeat_interleave(8, 0)
            if m == "independent"
            else q0
        )
        w = torch.zeros_like(t)
        for i in range(8):
            w = update(w, x.mT @ (x @ w - y) / 24, q)
            if i == 0:
                first = w
        train = time.perf_counter() - start
        files = [pack(u) for u in w]
        w = torch.stack([load(raw)[0] for raw in files])

        def loss(u):
            return (z @ u - target).square().sum((1, 2)) / target.square().sum((1, 2))

        err = loss(w)
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            z @ w
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            first=float(loss(first).mean()),
            worst=float(err.max()),
            model=len(files[0]),
            opt=len(geometry),
            sha=hashlib.sha256(b"".join(files)).hexdigest(),
            train_s=train,
            eval_s=statistics.median(ts),
            mac=768,
            step_mac=2 * 768 * (24 + (0 if q is None else q.size(-1))),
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
