import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=2, vocab_size=24, n_layer=4, n_head=2, n_embd=16, bias=False, dropout=0.0
)


import itertools


def hidden(net, x, skip):
    t = net.transformer
    h = t.wte(x) + t.wpe(torch.arange(2))
    for j, l in enumerate(t.h):
        if j not in skip:
            h = l(h)
    return h[:, 1]


def output(net, h, c):
    g, b = c.chunk(2, -1)
    return net.lm_head(net.transformer.ln_f(h * (1 + g) + b))


def correction(m, p, skip):
    if m in ("full", "drop"):
        return torch.zeros(32)
    if m == "global":
        return p[0]
    z = p[list(skip)].sum(0)
    if m == "bias":
        return torch.cat([torch.zeros_like(z), z])
    return z / len(skip) if m == "mean" else z


def pack(net, m, p, skip=None):
    base = b"".join(
        u.detach().numpy().tobytes()
        for name, u in net.named_parameters()
        if not (
            skip
            and name.startswith("transformer.h.")
            and int(name.split(".")[2]) in skip
        )
    )
    z = p if skip is None or m in ("full", "drop") else correction(m, p, skip)
    return (
        json.dumps([m, len(base), skip, 4, 16, 2, 24, 2, list(z.shape)])
        .encode()
        .ljust(128)
        + base
        + z.detach().numpy().tobytes()
    )


def load(raw):
    m, n, skip, *_, shape = json.loads(raw[:128])
    net = (
        GPT(GPTConfig(**dict(cfg, n_layer=4 - len(skip or []))))
        .eval()
        .requires_grad_(False)
    )
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(raw, "f", n // 4, 128)), net.parameters()
    )
    return net, torch.tensor(np.frombuffer(raw, "f", offset=128 + n)).reshape(shape)


def run(seed, kind):
    torch.manual_seed(seed)
    task = torch.rand(8, 16).argsort(1)
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(16)).T
    y = task[o, x]
    tokens = torch.stack([16 + o, x], 1)
    net = GPT(GPTConfig(**cfg))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for j in range(600):
        opt.zero_grad()
        loss = ce(output(net, hidden(net, tokens, [j % 5]), torch.zeros(32)), y)
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    h = torch.stack([hidden(net, tokens, [j]) for j in range(4)])
    for m in ["full", "drop", "global", "bias", "mirror", "mean"]:
        p = (
            torch.zeros(0)
            if m in ("full", "drop")
            else torch.zeros(
                1 if m == "global" else 4, 16 if m == "bias" else 32, requires_grad=True
            )
        )
        if p.numel():
            opt = torch.optim.Adam([p], lr=0.03)
            for _ in range(120):
                opt.zero_grad()
                c = torch.stack([correction(m, p, [j]) for j in range(4)])
                loss = ce(output(net, h, c[:, None]).flatten(0, 1), y.repeat(4))
                loss.backward()
                opt.step()
        raw = pack(net, m, p)
        model, bank = load(raw)
        errors = []
        acc = []
        times = []
        hashes = []
        for skip in itertools.combinations(
            range(4), 0 if m == "full" else 2 if kind == "aligned" else 3
        ):

            def predict():
                return output(
                    model, hidden(model, tokens, skip), correction(m, bank, skip)
                )

            z = predict()
            sliced = pack(net, m, p, skip)
            sub, v = load(sliced)
            torch.testing.assert_close(
                z,
                output(
                    sub, hidden(sub, tokens, ()), v if v.numel() else torch.zeros(32)
                ),
            )
            hashes.append(hashlib.sha256(sliced).hexdigest())
            errors.append(float(ce(z, y)))
            acc.append(float((z.argmax(1) == y).float().mean()))
            ts = []
            for _ in range(7):
                start = time.perf_counter()
                predict()
                ts.append(time.perf_counter() - start)
            times.append(statistics.median(ts))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=statistics.mean(errors),
            acc=statistics.mean(acc),
            model=len(raw),
            fixed=len(sliced),
            sha=hashlib.sha256(raw).hexdigest(),
            fixed_hashes=hashes,
            eval_s=statistics.mean(times),
            mac=(4 - len(skip)) * (2 * 12 * 16**2 + 2 * 4 * 16) + 16 * 24,
            subset_nll=errors,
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
