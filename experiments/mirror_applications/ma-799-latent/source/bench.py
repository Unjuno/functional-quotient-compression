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


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


def data(n):
    x = 0.1 * rand(8, n, 4)
    x[0] *= 10
    return x, (x[0] > 0).float()


def scan(p, x, h=0):
    a, b, c, d = p
    for u in x:
        h = torch.tanh(u @ a + (h @ b if torch.is_tensor(h) else 0) + c)
    return h


def tail(p, x, h):
    return scan(p, x, h) @ p[-1]


def train():
    p = [rand(4, 32) / 2, torch.eye(32) * 0.8, torch.zeros(32), rand(32, 4) / 6]
    opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.01)
    for _ in range(400):
        x, y = data(64)
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(
            tail(p, x, 0), y
        ).backward()
        opt.step()
    return [u.detach() for u in p]


def discover(p, x):
    h = scan(p, x[:4])
    step = 0.05 * torch.eye(32)[:, None]
    z = (tail(p, x[4:], h + step) - tail(p, x[4:], h - step)) / 0.1
    return torch.linalg.svd(z.flatten(1), full_matrices=False).U[
        :, :4
    ], torch.linalg.svd(h - h.mean(0), full_matrices=False).Vh[:4].T


def run(seed, kind):
    torch.manual_seed(seed)
    start = time.perf_counter()
    raw = pack(*train())
    train_s = time.perf_counter() - start
    p = load(raw)
    start = time.perf_counter()
    v, a = discover(p, data(128)[0])
    probe_s = time.perf_counter() - start
    x, y = data(512)
    h = scan(p, x[:4])
    base = tail(p, x[4:], h)
    d = rand(512, 32) * (0.1 if kind == "aligned" else 1.5)
    ref = tail(p, x[4:], h + d) - base
    for m, b in zip(
        ["full", "mirror", "pca", "random", "half", "weight"],
        [
            None,
            v,
            a,
            torch.linalg.qr(rand(32, 4)).Q,
            v[:, :2],
            torch.linalg.svd(p[1]).U[:, :4],
        ],
    ):
        frame = b"" if b is None else pack(b)
        if frame:
            (b,) = load(frame)

        def apply():
            return tail(p, x[4:], h + (d if b is None else d @ b @ b.T)) - base

        out, e = timed(apply)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - ref).norm() / ref.norm()),
            acc=float(((base > 0) == y).float().mean()),
            flip=float(((out + base > 0) != (ref + base > 0)).float().mean()),
            model=len(raw) + len(frame),
            basis=len(frame),
            mac=4 * (128 + 1024) + 128 + (2 * b.numel() if frame else 0),
            sha=hashlib.sha256(raw + frame).hexdigest(),
            train_s=train_s,
            probe_s=probe_s,
            eval_s=e,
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
