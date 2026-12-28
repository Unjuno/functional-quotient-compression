import sys, csv, json, hashlib, time
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../ma-776-chart/source")
from chart import chart, pack, restore, WORDS, Tokenizer

ROOT = Path("/dev/shm/ma777")
MODES = "always mean additive raw independent mirror".split()


def prompts(seed, n):
    lo = {1: 100, 777: 200, 77701: 300, 77702: 400, 77703: 500}[seed]
    r = np.random.default_rng(seed)
    pairs = [(lo + i, int(r.integers(100, 999))) for i in range(n)]
    return [
        [f"Is {a} {op} {b}? Answer:" for a, b in pairs]
        for op in ["greater than", "smaller than", "equal to", "different from"]
    ]


def extract(dev):
    from transformers import GPTNeoXForCausalLM

    ROOT.mkdir(exist_ok=True)
    net = GPTNeoXForCausalLM.from_pretrained(
        "model", local_files_only=True, dtype=t.float32
    ).eval()
    tok = Tokenizer.from_file("model/tokenizer.json")
    with t.no_grad():
        t.save(
            net.embed_out.weight[[tok.encode(" " + w).ids[0] for w in WORDS]].clone(),
            ROOT / "head.pt",
        )
        for seed in [1, 777] if dev else [77701, 77702, 77703]:
            n = {1: 32, 777: 8}.get(seed, 16)
            groups = prompts(seed, n)
            rows = []
            for i, prefix in enumerate(
                [""] + ["Respond with " + w + ". " for w in WORDS]
            ):
                seq = [
                    t.tensor(tok.encode(prefix + s).ids)
                    for j, g in enumerate(groups)
                    for s in g
                    if seed != 1 or j != i - 1
                ]
                x = t.nn.utils.rnn.pad_sequence(seq, batch_first=True)
                h = net.gpt_neox(x).last_hidden_state[
                    t.arange(len(seq)), t.tensor(list(map(len, seq))) - 1
                ]
                z = t.zeros(4, n, 512)
                z[[j for j in range(4) if seed != 1 or j != i - 1]] = h.reshape(
                    -1, n, 512
                )
                rows.append(z)
            t.save(t.stack(rows), ROOT / f"{seed}.pt")


def apply(m, p, x):
    cent, b, c, *w = p
    if not w:
        return x[None] + b[:, None, None] + c[None, :, None]
    shift = cent.mean(0) if m != "raw" else 0
    z = x.flatten(0, 1) - shift
    h = chart(z, w)
    code = (
        (b[:, None] + c[None, :])[:, :, None, :]
        .expand(-1, -1, x.size(1), -1)
        .flatten(1, 2)
    )
    return chart(h + code, w, True).reshape(4, *x.shape) + shift


def fit(m, d):
    x = d[0]
    cent = x.mean(1)
    mask = ~t.eye(4, dtype=t.bool)
    y = (d[1:] - x).mean(2)
    b = t.stack([v[j].mean(0) for v, j in zip(y, mask)])
    c = t.zeros_like(b)
    if m in ("mean", "always"):
        return [cent, b, c]
    a = t.eye(4)
    i, j = mask.nonzero(as_tuple=True)
    beta = t.linalg.lstsq(
        t.cat([a[i], a[j]], 1).double(), y[mask].double(), driver="gelsd"
    ).solution.float()
    b, c = beta.chunk(2)
    if m == "additive":
        return [cent, b, c]
    n = 4 if m == "independent" else 1
    p = [cent, b, c] + [t.randn(n, a, b) * 0.01 for a, b in [(256, 8), (8, 256)] * 2]
    opt = t.optim.Adam([v.requires_grad_() for v in p[1:]], lr=0.003)
    for _ in range(150):
        opt.zero_grad()
        loss = (apply(m, p, x)[mask] - d[1:][mask]).square().mean()
        loss.backward()
        opt.step()
    return [v.detach() for v in p]


def route(m, p, x):
    cent, b, c, *w = p
    code = (b + c)[:, None, None, :]
    if w:
        shift = cent.mean(0) if m != "raw" else 0
        h = chart(x.flatten(0, 1) - shift, w)
        z = chart(h + code.flatten(1, 2), w, True).reshape(4, *x.shape) + shift
    else:
        z = x[None] + code
    idx = t.arange(4)
    r = t.cdist(x, p[0]).argmin(-1)
    gate = r[None] == idx[:, None, None]
    if m == "always":
        gate = t.ones_like(gate)
    return (z - x) * gate[:, :, :, None], gate


def main(stage):
    dev = stage == "development"
    if len(sys.argv) > 2:
        extract(dev)
    read = lambda k: t.load(ROOT / f"{k}.pt", weights_only=True)
    train = read(1)
    head = read("head")
    rows = []
    for seed in [777] if dev else [77701, 77702, 77703]:
        d = read(seed)
        x = d[0]
        idx = t.arange(4)
        mask = ~t.eye(4, dtype=t.bool)
        target = d[1:][idx, idx] - x
        for m in MODES:
            t.manual_seed(seed)
            start = time.perf_counter()
            p = fit(m, train)
            fit_s = time.perf_counter() - start
            b = pack(m, p)
            args = restore(b)
            delta, gate = route(*args, x)
            t.testing.assert_close(delta, route(m, p, x)[0], rtol=0, atol=0)
            start = time.perf_counter()
            for _ in range(30):
                route(*args, x)
            us = (time.perf_counter() - start) * 1e6 / (30 * 16 * x.size(1))
            z = delta[idx, idx]
            lift = (z * head[:, None]).sum(-1)
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(b)
                    + sum(f.stat().st_size for f in Path("model").iterdir()),
                    adapter_B=len(b),
                    train=384,
                    test=4 * x.size(1),
                    steps=150 if len(p) > 3 else 0,
                    mac_four=2048
                    + dict(mirror=20480, raw=20480, independent=32768).get(m, 0),
                    fit_s=fit_s,
                    us=us,
                    error=float(t.linalg.norm(z - target) / t.linalg.norm(target)),
                    success=float((lift > 0).float().mean()),
                    lift=float(lift.mean()),
                    recall=float(gate[idx, idx].float().mean()),
                    false=float(gate[mask].float().mean()),
                    off=float(delta[mask].norm(dim=-1).mean()),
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
                    [
                        r[k]
                        for k in (
                            "adapter_B",
                            "us",
                            "error",
                            "success",
                            "lift",
                            "recall",
                            "false",
                            "off",
                        )
                    ]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            )
            .round(5)
            .tolist(),
        )


if __name__ == "__main__":
    main(sys.argv[1])
