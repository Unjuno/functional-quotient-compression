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


import io, copy, functools

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

F = torch.nn.functional


def model(n):
    return GPT(
        GPTConfig(
            block_size=32,
            vocab_size=n,
            n_layer=1,
            n_head=1,
            n_embd=16,
            bias=False,
            dropout=0.0,
        )
    )


def batch(d, n):
    i = torch.randint(len(d) - 32, (n,))
    return d[i[:, None] + torch.arange(33)]


@functools.lru_cache(None)
def fixture(seed):
    raw = Path("/tmp/ma890.txt").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
    )
    alphabet = sorted(set(raw))
    d = torch.tensor([alphabet.index(t) for t in raw])
    torch.manual_seed(seed)
    m = model(len(alphabet))
    opt = torch.optim.AdamW(m.parameters(), lr=0.005)
    for _ in range(200):
        b = batch(d[: len(d) * 8 // 10], 16)
        opt.zero_grad()
        m(b[:, :32], b[:, 1:].contiguous())[1].backward()
        opt.step()
    return (
        m.eval(),
        batch(d[len(d) * 8 // 10 : len(d) * 9 // 10], 64),
        batch(d[len(d) * 9 // 10 :], 256),
    )


def front(t, x):
    b = t.transformer.h[0]
    h = t.transformer.wte(x) + t.transformer.wpe(torch.arange(32))
    h = (h + b.attn(b.ln_1(h)))[:, -1]
    return h, b.ln_2(h)


def aff(x):
    return torch.cat([x, torch.ones_like(x[:, :1])], 1)


def bridge(x, y, f, g):
    a = torch.linalg.pinv(aff(x)) @ y
    b = torch.linalg.pinv(aff(f(aff(x) @ a))) @ g(x)
    return torch.stack([a, b])


def wire(x):
    return torch.tensor(np.frombuffer(x.contiguous().numpy().tobytes(), "f")).view_as(x)


def mlp(x, p):
    return F.linear(F.gelu(F.linear(x, p[0])), p[1])


def play(m, p, clients, hz, stress):
    out = []
    if m == "mirror":
        maps = (p[2] + p[3] @ p[4]).view(4, 2, 17, 16)
    if m == "affine":
        maps = p[2]
    if m == "mean":
        maps = p[2].expand(4, -1, -1, -1)
    for i, (t, (h, x)) in enumerate(zip(clients, hz)):
        if m == "private":
            y = mlp(x, p[2 * i : 2 * i + 2])
        elif m == "skip":
            y = 0
        else:
            z = x if m == "direct" else aff(x) @ maps[i, 0]
            z = wire(z)
            if stress:
                z[:, ::2] = 0
            y = wire(mlp(z, p))
            if m != "direct":
                y = aff(y) @ maps[i, 1]
        out.append(t.lm_head(t.transformer.ln_f(h + y)))
    return torch.stack(out)


def weights(t):
    return list(t.transformer.h[0].mlp.parameters())


def run(seed, kind):
    donor, c, b = fixture(seed)
    ts = [fixture(seed + i)[0] for i in range(1, 5)]
    with torch.no_grad():
        hz = [front(t, b[:, :32]) for t in ts]
        ref = torch.stack([t(b[:, :32])[0][:, 0] for t in ts])
        f = donor.transformer.h[0].mlp
        a = torch.stack(
            [
                bridge(
                    front(t, c[:, :32])[1],
                    front(donor, c[:, :32])[1],
                    f,
                    t.transformer.h[0].mlp,
                )
                for t in ts
            ]
        )
        u = a.mean(0)
        z = (a - u).flatten(1)
        v = torch.linalg.svd(z, full_matrices=False).Vh[:2]
        w = weights(donor)
        for m, q in dict(
            mirror=w + [u.flatten(), z @ v.T, v],
            private=sum([weights(t) for t in ts], []),
            affine=w + [a],
            mean=w + [u],
            direct=w,
            skip=[torch.empty(0)],
        ).items():
            raw = pack(*q)
            p = load(raw)
            y, e = timed(lambda: play(m, p, ts, hz, kind == "stress"))
            if m == "private":
                torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=F.cross_entropy(y.flatten(0, 1), b[:, 32].repeat(4)).item(),
                agree=float((y.argmax(-1) == ref.argmax(-1)).float().mean()),
                model=len(raw),
                wire=0 if m in ("private", "skip") else 128,
                mac=(0 if m == "skip" else 2048)
                + (544 if m in ("mirror", "affine", "mean") else 0),
                eval_s=e,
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
