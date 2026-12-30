import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=2, vocab_size=24, n_layer=1, n_head=2, n_embd=24, bias=False, dropout=0.0
)


def step(m, b, c, x, e):
    v = e[c]
    if m in ("last", "oracle"):
        return None, v
    if m == "context":
        b = c[:, None] if b is None else torch.cat([b, c[:, None]], 1)
        w = 0.65 ** torch.arange(b.shape[1] - 1, -1, -1)
        w[1:] *= 0.35
        return b, (e[b.long()] * w[None, :, None]).sum(1)
    if m == "fast":
        if b is None:
            b = torch.zeros(len(x), 16, 24)
        idx = torch.arange(len(x))
        b[idx, x] += 0.35 * (v - b[idx, x])
        return b, b[idx, x]
    if m == "votes":
        v = torch.nn.functional.one_hot(c, 8).float()
    b = v if b is None else 0.65 * b + 0.35 * v
    return b, e[b.argmax(1)] if m == "votes" else b


def logits(net, v, x):
    t = net.transformer
    h = t.h[0](torch.stack([v, t.wte(x)], 1) + t.wpe(torch.arange(2)))
    return net.lm_head(t.ln_f(h[:, 1]))


def pack(net, m):
    return json.dumps([m, 24, 2, 1, 2, 24, 0.35, 16, 8]).encode().ljust(128) + b"".join(
        p.detach().numpy().tobytes() for p in net.parameters()
    )


def load(raw):
    net = GPT(GPTConfig(**cfg))
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(raw, "f", offset=128)), net.parameters()
    )
    return net.eval().requires_grad_(False)


def run(seed, kind):
    torch.manual_seed(seed)
    task = torch.rand(8, 16).argsort(1)
    net = GPT(GPTConfig(**cfg))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    x = torch.arange(16).repeat(8)
    op = torch.arange(8).repeat_interleave(16)
    for _ in range(500):
        opt.zero_grad()
        loss = ce(logits(net, net.transformer.wte(16 + op), x), task.flatten())
        loss.backward()
        opt.step()
    period = 32 if kind == "aligned" else 8
    truth = (
        torch.randint(1, 8, (256 // period, 32)).cumsum(0).repeat_interleave(period, 0)
        % 8
    )
    cues = (truth + (torch.rand(256, 32) < 0.25) * torch.randint(1, 8, (256, 32))) % 8
    xs = torch.randint(16, (256, 32))
    y = task[truth, xs]
    for m in ["oracle", "last", "context", "mirror", "fast", "votes"]:
        raw = pack(net, m)
        model = load(raw)
        e = model.transformer.wte.weight[16:]
        times = []
        for _ in range(4):
            b = None
            preds = []
            start = time.perf_counter()
            for c, x in zip(truth if m == "oracle" else cues, xs):
                b, v = step(m, b, c, x, e)
                preds.append(logits(model, v, x).argmax(1))
            times.append(time.perf_counter() - start)
        state = (
            b""
            if b is None
            else b[0].numpy().astype("u1" if m == "context" else "f").tobytes()
        )
        correct = (torch.stack(preds) == y).float().reshape(-1, period, 32)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float(correct.mean()),
            early=float(correct[1:, :3].mean()),
            late=float(correct[:, -3:].mean()),
            model=len(raw) + len(state),
            state=len(state),
            sha=hashlib.sha256(raw + state).hexdigest(),
            eval_s=statistics.median(times[1:]),
            mac=2 * (4 * 24**2 + 2 * 24 * 96) + 2 * 4 * 24 + 24**2,
            update_mult=dict(context=128.5 * 24, mirror=48, fast=24, votes=16).get(
                m, 0
            ),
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
