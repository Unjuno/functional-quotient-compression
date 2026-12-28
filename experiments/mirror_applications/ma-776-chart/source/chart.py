import torch as t
import numpy as np
import sys, json, csv, time, hashlib
from pathlib import Path
from tokenizers import Tokenizer

t.set_num_threads(1)
WORDS = ["yes", "no", "true", "false"]
MODES = "identity mean affine independent mirror".split()


def prompts(seed, n):
    r = np.random.default_rng(seed)
    lo = {1: 10, 776: 30, 77601: 40, 77602: 60, 77603: 80}[seed]
    pairs = r.choice(900 if seed != 776 else 800, size=n, replace=False)
    a = [(lo + i // 90, 10 + i % 90) for i in pairs]

    def make(prefix):
        return [f"{prefix}Is {i} larger than {j}? Answer:" for i, j in a]

    return (
        [make("")]
        + [make("Respond with " + w + ". ") for w in WORDS]
        + [[f"Calculate {i} plus {j}. Result:" for i, j in a]]
    )


def extract(stage):
    from transformers import GPTNeoXForCausalLM

    net = GPTNeoXForCausalLM.from_pretrained(
        "model", local_files_only=True, dtype=t.float32
    ).eval()
    tok = Tokenizer.from_file("model/tokenizer.json")
    ids = [tok.encode(" " + w).ids for w in WORDS]
    assert all(len(i) == 1 for i in ids)
    root = Path("/dev/shm/ma776")
    root.mkdir(exist_ok=True)
    with t.no_grad():
        t.save(net.embed_out.weight[[i[0] for i in ids]].clone(), root / "head.pt")
        for seed in [1, 776] if stage == "development" else [77601, 77602, 77603]:
            rows = []
            for group in prompts(seed, {1: 64, 776: 16}.get(seed, 32)):
                seq = [t.tensor(tok.encode(s).ids) for s in group]
                lens = t.tensor([len(s) for s in seq])
                x = t.nn.utils.rnn.pad_sequence(seq, batch_first=True)
                h = net.gpt_neox(x).last_hidden_state[t.arange(len(x)), lens - 1]
                rows.append(h)
            t.save(t.stack(rows), root / f"{seed}.pt")


def chart(x, p, inverse=False):
    a, b = x.chunk(2, -1)
    l, r, s, v = p

    def f(z, u, w):
        return (z @ u).tanh() @ w

    if inverse:
        a = a - f(b, s, v)
        b = b - f(a, l, r)
    else:
        b = b + f(a, l, r)
        a = a + f(b, s, v)
    return t.cat([a, b], -1)


def predict(m, p, x):
    if m == "identity":
        return x.expand(4, -1, -1)
    if m == "mean":
        return x + p[0]
    if m == "affine":
        return x + p[0] + (x @ p[1]) @ p[2]
    return chart(chart(x, p[1:]) + p[0], p[1:], True)


def fit(m, data):
    x, y, u = data[0], data[1:5], data[5]
    if m == "identity":
        return []
    p = [(y - x).mean(1, keepdim=True)]
    if m == "mean":
        return p
    if m == "affine":
        p += [t.randn(4, 512, 4) * 0.01, t.randn(4, 4, 512) * 0.01]
    else:
        n = 4 if m == "independent" else 1
        p += [t.randn(n, a, b) * 0.01 for a, b in [(256, 8), (8, 256)] * 2]
    opt = t.optim.Adam([a.requires_grad_() for a in p], lr=0.003)
    for _ in range(150):
        opt.zero_grad()
        loss = (predict(m, p, x) - y).square().mean() + 0.25 * (
            predict(m, p, u) - u
        ).square().mean()
        loss.backward()
        opt.step()
    return [a.detach() for a in p]


def pack(m, p):
    return json.dumps([m, [list(v.shape) for v in p]]).encode().ljust(128) + b"".join(
        v.numpy().astype("<f4").tobytes() for v in p
    )


def restore(b):
    m, shapes = json.loads(b[:128])
    p = []
    a = np.frombuffer(b, "<f4", offset=128)
    for s in shapes:
        n = np.prod(s)
        p.append(t.from_numpy(a[:n].copy()).reshape(s))
        a = a[n:]
    assert not len(a)
    return m, p


def main(stage):
    dev = stage == "development"
    rows = []
    root = Path("/dev/shm/ma776")
    read = lambda k: t.load(root / f"{k}.pt", weights_only=True)
    base = sum(f.stat().st_size for f in Path("model").iterdir())
    head = read("head")
    for seed in [776] if dev else [77601, 77602, 77603]:
        data = read(seed)
        x, y, u = data[0], data[1:5], data[5]
        for m in MODES:
            t.manual_seed(seed)
            start = time.perf_counter()
            p = fit(m, read(1))
            fit_s = time.perf_counter() - start
            b = pack(m, p)
            args = restore(b)
            z = predict(*args, x)
            t.testing.assert_close(z, predict(m, p, x), atol=0, rtol=0)
            start = time.perf_counter()
            for _ in range(100):
                predict(*args, x)
            us = (time.perf_counter() - start) * 1e6 / (400 * len(x))
            cycle = None
            if m in ("mirror", "independent"):
                cycle = float((chart(chart(x, p[1:]), p[1:], True) - x).abs().max())
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=base + len(b),
                    adapter_B=len(b),
                    train=64,
                    test=len(x),
                    steps=150 if m not in ("identity", "mean") else 0,
                    mac_four=dict(mirror=20480, independent=32768, affine=16384).get(
                        m, 0
                    ),
                    fit_s=fit_s,
                    us=us,
                    error=float(t.linalg.norm(z - y) / t.linalg.norm(y - x)),
                    off=float(
                        t.linalg.norm(predict(*args, u) - u) / (2 * t.linalg.norm(u))
                    ),
                    lift=float(((z - x) * head[:, None]).sum(-1).mean()),
                    cycle=cycle,
                    sha256=hashlib.sha256(b).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            np.mean(
                [
                    [r[k] for k in ("bytes", "adapter_B", "us", "error", "off", "lift")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            )
            .round(6)
            .tolist(),
        )


if __name__ == "__main__":
    if len(sys.argv) > 2:
        extract(sys.argv[1])
    main(sys.argv[1])
