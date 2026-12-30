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


def block(x, w):
    return torch.einsum("...ngi,...gij->...ngj", x.unflatten(-1, (8, 4)), w).flatten(-2)


def gs(x, w, inv=False):
    u, v = w.unbind(-4)
    if inv:
        return block(
            block(x, v.mT).unflatten(-1, (4, 8)).transpose(-2, -1).flatten(-2), u.mT
        )
    return block(block(x, u).unflatten(-1, (8, 4)).transpose(-2, -1).flatten(-2), v)


def attend(q, k, v):
    return ((q @ k.mT) / 32**0.5).softmax(-1) @ v


def read(p, q, m):
    k, v = p[:2]
    if m == "tied":
        return attend(q, k, v)
    w = p[2]
    i = torch.arange(8)[:, None]
    r = (q[..., 0] > 0).long()
    if m == "static":
        r.zero_()
    if m == "write":
        u, z = w[:, i, p[3].long()].unbind(0)
        return attend(q, gs(k[:, None], u).squeeze(-2), gs(v[:, None], z).squeeze(-2))
    u, z = w[:, i, r].unbind(0)
    x = q.unsqueeze(-2)
    if m == "full":
        return attend(x, gs(k, u), gs(v, z)).squeeze(-2)
    if m == "native":
        return (attend(x @ u.mT, k, v) @ z).squeeze(-2)
    return gs(attend(gs(x, u, True), k, v), z).squeeze(-2)


def run(seed, kind):
    torch.manual_seed(seed)
    k, v = rand(512, 32), rand(512, 32) * 4
    q = rand(8, 16, 32)
    w = torch.linalg.qr(rand(2, 8, 2, 2, 8, 4, 4)).Q
    # External write roles independent of the stored keys.
    labels = torch.randint(2, (512,)).float()
    ref = read([k, v, w, labels], q, "full" if kind == "aligned" else "write")
    target = ref.softmax(-1)
    for m in ["full", "mirror", "static", "write", "tied", "native"]:
        raw = pack(
            k,
            v,
            *(
                [w, labels]
                if m == "write"
                else []
                if m == "tied"
                else [gs(torch.eye(32), w)]
                if m == "native"
                else [w]
            ),
        )
        p = load(raw)
        out, e = timed(lambda: read(p, q, m))
        err = -(target * out.log_softmax(-1)).sum(-1).mean()
        mac = (
            0
            if m == "tied"
            else 2048
            if m == "native"
            else 512 * (512 if m == "full" else 32 if m == "write" else 1)
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err),
            diversity=float(out.var(0).mean()),
            drift=float((out - ref).abs().max()),
            model=len(raw),
            mac=mac,
            sha=hashlib.sha256(raw).hexdigest(),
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
