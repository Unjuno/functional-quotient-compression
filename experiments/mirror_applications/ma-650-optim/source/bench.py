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


def codes(seed):
    return (
        torch.randint(
            2, (8, 256), generator=torch.Generator().manual_seed(seed)
        ).float()
        * 2
        - 1
    )


def read(h, m, j, c, b):
    if m == "private":
        return h[j]
    if m == "reset":
        return torch.zeros(256)
    if m == "basis":
        return h * b[j]
    if m in ("mirror", "scaled"):
        return h * c[j] / (8 if m == "scaled" else 1)
    return h


def run(seed, kind):
    torch.manual_seed(seed)
    x0 = rand(256)
    b = torch.eye(8).repeat_interleave(32, 1)
    a = 0.1 + 0.9 * torch.rand(8, 256)
    if kind == "aligned":
        a *= b
    c = codes(seed)
    for m in ["shared", "private", "reset", "mirror", "scaled", "basis"]:
        x = x0.clone()
        h = torch.zeros((8, 256) if m == "private" else 0 if m == "reset" else 256)
        shadow = torch.zeros(8, 256)
        num = den = 0.0
        start = time.perf_counter()
        for i in range(192):
            j = i % 8
            g = a[j] * x
            old = read(h, m, j, c, b)
            num += (old - shadow[j]).square().sum().item()
            den += shadow[j].square().sum().item()
            shadow[j] = 0.8 * shadow[j] + g
            v = 0.8 * old + g
            if m == "private":
                h[j] = v
            elif m == "shared":
                h = v
            elif m == "basis":
                h += b[j] * (v - old)
            elif m != "reset":
                h += c[j] * (v - old)
            x = x - 0.15 * v
        train = time.perf_counter() - start
        raw = pack(x)
        (x,) = load(raw)
        payload = pack(h)
        if m in ("mirror", "scaled"):
            payload += seed.to_bytes(8, "little")
            c = codes(int.from_bytes(payload[-8:], "little"))
        assert torch.equal(h, load(payload[: 128 + h.numel() * 4])[0])
        ts = []
        for _ in range(8):
            start = time.perf_counter()
            read(h, m, 0, c, b)
            ts.append(time.perf_counter() - start)
        e = (a * x.square()).sum(1) / (a * x0.square()).sum(1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(e.mean()),
            worst=float(e.max()),
            cross=num / den,
            model=len(raw),
            opt=len(payload),
            sha=hashlib.sha256(raw).hexdigest(),
            train_s=train,
            eval_s=statistics.median(ts[1:]),
            binding_mult=512 if m in ("basis", "mirror", "scaled") else 0,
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
