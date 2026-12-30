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


import zlib


def bits(t):
    a = t.flatten().byte().numpy()
    return np.packbits(np.stack([a >> 1, a & 1], 1)).tobytes()


def unbits(raw, n):
    a = torch.tensor(np.unpackbits(np.frombuffer(raw, "uint8")).reshape(-1, 2)).long()
    return (2 * a[:, 0] + a[:, 1])[:n]


def encode(m, t):
    raw = bits(t)
    if m == "packed":
        return b"p" + raw
    if m == "zlib":
        return b"z" + zlib.compress(raw, 9)
    x = t[0]
    y = (t[:, 0] - x[0]) % 4
    idx = torch.where(((x + y[:, None]) % 4 != t).flatten())[0]
    patch = b"".join(
        int(i).to_bytes(2, "little") + bytes([int(t.flatten()[i])]) for i in idx
    )
    code = b"f" + bits(torch.cat([x, y])) + patch
    return code if len(code) < len(raw) + 1 else b"p" + raw


def decode(code):
    if code[0] != 102:
        return unbits(
            zlib.decompress(code[1:]) if code[0] == 122 else code[1:], 4160
        ).view(64, 65)
    u = unbits(code[1:34], 129)
    t = (u[:65] + u[65:, None]) % 4
    for k in range(34, len(code), 3):
        t.view(-1)[int.from_bytes(code[k : k + 2], "little")] = code[k + 2]
    return t


def play(m, code, p, t, h, x, ids):
    table = decode(code) if code else torch.full((64, 65), int(m == "skip") * 3)
    mask = table[:, ids].flatten()
    z = x.repeat(64, 1)
    y = torch.zeros_like(z)
    for k in range(3):
        hit = mask == k
        if not hit.any():
            continue
        a = z[hit]
        if k == 0:
            y[hit] = mlp(a, p)
        else:
            u, v = p[-1][k - 1]
            if m == "shuffle":
                a = a.roll(1, 0)
            y[hit] = aff(mlp(aff(a) @ u, p[2 * k : 2 * k + 2])) @ v
    return t.lm_head(t.transformer.ln_f(h.repeat(64, 1) + y)), mask


def run(seed, kind):
    t, c, b = fixture(seed)
    donors = [fixture(seed + i)[0] for i in (100, 200)]
    torch.manual_seed(seed + 333)
    table = (torch.randint(4, (64, 1)) + torch.randint(4, (1, 65))) % 4
    if kind == "stress":
        table = torch.randint(4, (64, 65))
    with torch.no_grad():
        h, x = front(t, b[:, :32])
        g = t.transformer.h[0].mlp
        bridges = torch.stack(
            [
                bridge(
                    front(t, c[:, :32])[1],
                    front(d, c[:, :32])[1],
                    d.transformer.h[0].mlp,
                    g,
                )
                for d in donors
            ]
        )
        raw = pack(
            *[w for a in [t] + donors for w in a.transformer.h[0].mlp.parameters()],
            bridges,
        )
        p = load(raw)
        for m in ["packed", "mirror", "zlib", "native", "skip", "shuffle"]:
            code = b"" if m in ("native", "skip") else encode(m, table)
            (y, r), e = timed(lambda: play(m, code, p, t, h, x, b[:, 31]))
            if m == "packed":
                ref = y
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=F.cross_entropy(y, b[:, 32].repeat(64)).item(),
                exact=int(
                    torch.equal(y, ref) and torch.equal(r, table[:, b[:, 31]].flatten())
                ),
                agree=float((y.argmax(1) == ref.argmax(1)).float().mean()),
                model=len(raw) + len(code),
                program=len(code),
                mac=float(
                    ((r != 3) * 2048 + ((r == 1) | (r == 2)) * 544).float().mean()
                ),
                eval_s=e,
                sha=hashlib.sha256(raw + code).hexdigest(),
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
