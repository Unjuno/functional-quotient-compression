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


def update(h, k, v):
    for a, b in zip(k, v):
        x = a[:, None]
        h = h + 0.8 * x.transpose(1, 2) @ (b[:, None] - x @ h)
    return h


def restore(m, raw):
    if m == "zero":
        return torch.zeros(16, 32, 32)
    p = load(raw)
    if m == "kv":
        return update(torch.zeros(16, 32, 32), *p)
    if m == "full":
        return p[0]
    return p[0] @ p[1]


def run(seed, kind):
    torch.manual_seed(seed)
    q = torch.linalg.qr(rand(32, 4)).Q.T
    r = torch.linalg.qr(rand(32, 4)).Q.T
    k = torch.nn.functional.normalize(rand(1024, 16, 32), dim=-1)
    a = rand(1280, 16, 4) @ q
    b = rand(1280, 16, 32)
    v = a if kind == "aligned" else b
    basis = torch.linalg.svd(v[1024:].mean(1), full_matrices=False).Vh[:4]
    probe = k[:32].transpose(0, 1)
    ref = []
    h = torch.zeros(16, 32, 32)
    for i in range(0, 1024, 128):
        h = update(h, k[i : i + 128], v[i : i + 128])
        ref.append(probe @ h)
    for m in ["mirror", "full", "svd", "kv", "random", "zero"]:
        h = torch.zeros_like(h)
        errors = []
        for i in range(0, 1024, 128):
            n = i + 128
            h = update(h, k[i:n], v[i:n])
            if m == "full":
                raw = pack(h)
            elif m == "zero":
                raw = pack()
            elif m == "kv":
                raw = pack(k[:n], v[:n])
            elif m == "svd":
                u, s, t = torch.linalg.svd(h)
                raw = pack(u[:, :, :4] * s[:, None, :4], t[:, :4])
            else:
                z = basis if m == "mirror" else r
                raw = pack(h @ z.T, z)
            h = restore(m, raw)
            target = ref[i // 128]
            errors.append(float((probe @ h - target).norm() / target.norm()))
        _, e = timed(lambda: restore(m, raw))
        _, f = timed(lambda: update(h, k[:128], v[:128]))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=errors[-1],
            first=errors[0],
            worst=max(errors),
            exact=torch.equal(probe @ h, ref[-1]),
            model=len(raw),
            mac={"mirror": 65536, "random": 65536, "svd": 65536, "kv": 33554432}.get(
                m, 0
            ),
            eval_s=e,
            update_s=f,
            sha=hashlib.sha256(raw).hexdigest(),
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
