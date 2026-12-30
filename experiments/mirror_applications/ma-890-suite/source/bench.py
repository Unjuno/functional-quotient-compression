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


def parts(m, x):
    t = m.transformer
    h = t.wte(x) + t.wpe(torch.arange(x.shape[1]))
    q, k, v = t.h[0].attn.c_attn(t.h[0].ln_1(h)).chunk(3, -1)
    return h[:, -1:], q[:, -1:], k, v


def scores(q, k):
    return (q @ k.transpose(1, 2) / 4).softmax(-1)


def fit(x, y, w):
    a = x.flatten(0, 1)
    b = y.flatten(0, 1)
    u = a.T * w.flatten()
    return torch.linalg.solve(u @ a + 0.001 * torch.eye(16), u @ b)


def predict(m, s, t, x, p):
    if m == "native":
        h, q, k, v = parts(t, x)
    else:
        _, _, k, v = parts(s, x)
        a = t.transformer
        h = a.wte(x[:, -1:]) + a.wpe.weight[-1]
        q = a.h[0].attn.c_attn(a.h[0].ln_1(h))[:, :, :16]
        if m == "mirror":
            q = q @ p[0].T
        elif m == "mixture":
            mask = k[:, :, :1] > 0
            k, v = [
                torch.where(mask, z @ p[i], z @ p[i + 2]) for i, z in enumerate((k, v))
            ]
        elif m != "direct":
            k, v = k @ p[0], v @ p[1]
    o = scores(q, k) @ v
    if m == "mirror":
        o = o @ p[1]
    b = t.transformer.h[0]
    h = h + b.attn.c_proj(o)
    return t.lm_head(t.transformer.ln_f(h + b.mlp(b.ln_2(h))))[:, 0]


def run(seed, kind):
    t, c, b = fixture(seed)
    s = copy.deepcopy(t) if kind == "aligned" else fixture(seed + 100)[0]
    torch.manual_seed(seed + 500)
    r = torch.linalg.qr(rand(2, 16, 16)).Q
    with torch.no_grad():
        if kind == "aligned":
            w = s.transformer.h[0].attn.c_attn.weight
            w[16:] = (r @ w[16:].view(2, 16, 16)).reshape(32, 16)
        _, q, k, v = parts(t, c[:, :32])
        _, _, a, d = parts(s, c[:, :32])

        def maps(w):
            return [fit(a, k, w), fit(d, v, w)]

        ridge = maps(torch.ones_like(a[:, :, 0]))
        mask = a[:, :, 0] > 0
        ref = t(b[:, :32])[0][:, 0]
        for m, p in dict(
            native=[],
            direct=[],
            mirror=list(r) if kind == "aligned" else ridge,
            ridge=ridge,
            weighted=maps(scores(q, k) * 32),
            mixture=maps(mask) + maps(~mask),
        ).items():
            buf = io.BytesIO()
            torch.save([t.state_dict(), None if m == "native" else s.state_dict()], buf)
            raw = buf.getvalue()
            tt, ss = torch.load(io.BytesIO(raw), weights_only=True)
            t.load_state_dict(tt)
            if ss:
                s.load_state_dict(ss)
            code = pack(*p) if p else b""
            pp = load(code) if p else []
            fn = lambda: predict(m, s, t, b[:, :32], pp)
            y = fn()
            ts = []
            for _ in range(31):
                start = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - start)
            if m == "native":
                torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=F.cross_entropy(y, b[:, 32]).item(),
                kl=F.kl_div(
                    y.double().log_softmax(-1),
                    ref.double().softmax(-1),
                    reduction="batchmean",
                ).item(),
                model=len(raw) + len(code),
                mapper=len(code),
                cache=8192 if m in ("ridge", "weighted", "mixture") else 4096,
                mac=dict(mirror=512, ridge=16384, weighted=16384, mixture=32768).get(
                    m, 0
                ),
                eval_s=statistics.median(ts),
                p95=float(np.percentile(ts, 95)),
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
