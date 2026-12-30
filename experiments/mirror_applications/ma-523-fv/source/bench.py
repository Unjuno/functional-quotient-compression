import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=2, vocab_size=48, n_layer=2, n_head=4, n_embd=32, bias=False, dropout=0.0
)


def first(net, x):
    t = net.transformer
    return t.h[0](t.wte(x) + t.wpe(torch.arange(2)))


def predict(net, x, ids, v):
    h = first(net, x)
    h[:, 0] = v[ids]
    return net.lm_head(net.transformer.ln_f(net.transformer.h[1](h)[:, 1]))


def world(seed, kind):
    torch.manual_seed(seed)
    net = GPT(GPTConfig(**cfg))
    rules = torch.stack(
        [
            torch.randperm(16)
            if j >= 24 or kind == "stress"
            else (torch.arange(16) + j % 4) % 16
            for j in range(32)
        ]
    )
    ids, q = torch.cartesian_prod(torch.arange(32), torch.arange(16)).T
    x = torch.stack([ids + 16, q], 1)
    y = rules[ids, q]
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(500):
        i = torch.randint(len(x), (128,))
        opt.zero_grad()
        loss = ce(net(x[i])[0][:, 0], y[i])
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    v = first(net, x[q == 0])[:, 0].numpy().copy()
    f = io.BytesIO()
    torch.save((cfg, net.state_dict()), f)
    base = f.getvalue()
    config, state = torch.load(io.BytesIO(base), weights_only=True)
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    x[:, 0] = 0
    return base, model, x[q > 0], ids[q > 0], y[q > 0], v


def pack(m, v, seed):
    k = {"rank8": 8, "rank9": 9}.get(m, 4)
    n = {"eighth": 4, "mirror": 8, "random": 8, "half": 16, "replace": 8}.get(m, 0)
    h = json.dumps([m, k, n, 32]).encode().ljust(128)
    if m == "full":
        return h + v.astype("<f4").tobytes()
    u, s, b = np.linalg.svd(v, full_matrices=False)
    a = u[:, :k] * s[:k]
    b = b[:k]
    r = v - a @ b
    mask = np.zeros(32, bool)
    if n:
        order = (
            np.random.default_rng(seed).permutation(32)
            if m == "random"
            else np.linalg.norm(r, axis=1).argsort()
        )
        mask[order[-n:]] = True
        h += np.packbits(mask).tobytes()
    parts = [
        b,
        a[~mask] if m == "replace" else a,
        v[mask] if m == "replace" else r[mask],
    ]
    return h + b"".join(j.astype("<f4").tobytes() for j in parts)


def load(buf):
    m, k, n, d = json.loads(buf[:128])
    if m == "full":
        return torch.tensor(np.frombuffer(buf, "<f4", offset=128).reshape(d, d))
    mask = (
        np.unpackbits(np.frombuffer(buf, "u1", 4, 128)).astype(bool)
        if n
        else np.zeros(d, bool)
    )
    p = np.frombuffer(buf, "<f4", offset=128 + 4 * int(n > 0))
    b = p[: k * d].reshape(k, d)
    end = len(p) - n * d
    a = p[k * d : end].reshape(-1, k)
    r = p[end:].reshape(n, d)
    if m == "replace":
        z = np.empty((d, d), "f")
        z[mask] = r
        z[~mask] = a @ b
    else:
        z = a @ b
        z[mask] += r
    return torch.tensor(z)


def run(seed, kind):
    base, model, x, ids, y, v = world(seed, kind)
    for m in [
        "full",
        "rank4",
        "rank8",
        "rank9",
        "random",
        "eighth",
        "mirror",
        "half",
        "replace",
    ]:
        start = time.perf_counter()
        b = pack(m, v, seed)
        fit = time.perf_counter() - start
        pred = predict(model, x, ids, load(b))
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            predict(model, x, ids, load(b))
            ts.append(time.perf_counter() - t)
        _, k, n, d = json.loads(b[:128])
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(ce(pred, y)),
            acc=float((pred.argmax(1) == y).float().mean()),
            tail=float(ce(pred[ids >= 24], y[ids >= 24])),
            model=len(base) + len(b),
            code=len(b),
            private=n,
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            extra_mac=0 if m == "full" else k * d * (d - n if m == "replace" else d),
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
