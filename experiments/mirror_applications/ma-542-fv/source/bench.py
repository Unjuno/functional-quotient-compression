import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from torch import nn
from pathlib import Path

torch.set_num_threads(1)


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.emb = nn.Embedding(16, 24)
        self.layer = nn.TransformerEncoderLayer(24, 2, 48, 0, batch_first=True)
        self.head = nn.Linear(24, 16)
        self.op = nn.Embedding(8, 4 if m == "mirror" else 24)
        self.proj = nn.Linear(4, 24, bias=False) if m == "mirror" else nn.Identity()
        self.time = nn.Embedding(2, 24) if m == "time" else None

    def forward(self, x, o, t):
        v = self.proj(self.op(o))
        if self.time is not None:
            v = v + self.time(t % 2)
        return self.head(self.layer(torch.stack([self.emb(x), v], 1))[:, 0])


def heads(net, x, o):
    a = net.layer.self_attn
    z = torch.stack([net.emb(x), net.op(o)], 1)
    q, k, v = [
        u.reshape(-1, 2, 2, 12).transpose(1, 2)
        for u in nn.functional.linear(z, a.in_proj_weight, a.in_proj_bias).chunk(3, -1)
    ]
    return nn.functional.scaled_dot_product_attention(q[:, :, :1], k, v).reshape(-1, 24)


def finish(net, x, h):
    l = net.layer
    z = l.norm1(net.emb(x) + l.self_attn.out_proj(h))
    return net.head(l.norm2(z + l.linear2(l.linear1(z).relu())))


def pack(m, net, v):
    base = b"".join(w.detach().numpy().tobytes() for w in net.parameters())
    b = json.dumps([m, len(base), 8, 24, 3, 2, 16, 48]).encode().ljust(128) + base
    if m in ["clean", "wrong", "exact"]:
        return b
    if m == "mirror":
        u, s, w = torch.linalg.svd(v, full_matrices=False)
        return (
            b
            + (u[:, :3] * s[:3]).half().numpy().tobytes()
            + w[:3].half().numpy().tobytes()
        )
    if m == "int8":
        scale = v.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        return (
            b
            + scale.numpy().tobytes()
            + (v / scale).round().numpy().astype("i1").tobytes()
        )
    if m in ("h0", "h1"):
        v = v.chunk(2, 1)[int(m[-1])]
    return b + v.numpy().tobytes()


def load(b):
    m, n, *_ = json.loads(b[:128])
    net = Net("native").eval()
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(b, "f", n // 4, 128)), net.parameters()
    )
    b = b[128 + n :]
    if m == "mirror":
        z = torch.tensor(np.frombuffer(b, "f2")).float()
        p = (z[:24].reshape(8, 3), z[24:].reshape(3, 24))
    elif m == "int8":
        p = (
            torch.tensor(np.frombuffer(b, "f", 8))[:, None],
            torch.tensor(np.frombuffer(b, "i1", offset=32)).reshape(8, 24),
        )
    else:
        p = torch.tensor(np.frombuffer(b, "f")).reshape(8, -1)
    return m, net, p


def predict(bank, x, o, bad):
    m, net, p = bank
    h = heads(net, x, o if m == "clean" else bad)
    if m == "exact":
        h = heads(net, x, o)
    elif m == "mirror":
        h = p[0][o] @ p[1]
    elif m == "int8":
        h = p[0][o] * p[1][o]
    elif m == "full":
        h = p[o]
    elif m == "shuffle":
        h = p[(o + 3) % 8]
    elif m == "h0":
        h[:, :12] = p[o]
    elif m == "h1":
        h[:, 12:] = p[o]
    return finish(net, x, h)


def run(seed, kind):
    torch.manual_seed(seed)
    task = torch.rand(8, 16).argsort(1)
    x = torch.arange(16).repeat(8)
    o = torch.arange(8).repeat_interleave(16)
    net = Net("native")
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(500):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(x, o, o), task.flatten())
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        v = heads(net, x[x < 8], o[x < 8]).reshape(8, 8, 24).mean(1)
        x, o = x[x >= 8], o[x >= 8]
        y = task[o, x]
        bad = (o + (1 if kind == "aligned" else 4)) % 8
        for m in [
            "clean",
            "wrong",
            "exact",
            "full",
            "h0",
            "h1",
            "mirror",
            "int8",
            "shuffle",
        ]:
            raw = pack(m, net, v)
            bank = load(raw)
            z = predict(bank, x, o, bad)
            if m in ["clean", "exact"]:
                torch.testing.assert_close(z, net(x, o, o), atol=1e-4, rtol=1e-4)
            times = []
            for _ in range(7):
                start = time.perf_counter()
                predict(bank, x, o, bad)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                acc=float((z.argmax(1) == y).float().mean()),
                nll=float(nn.functional.cross_entropy(z, y)),
                model=len(raw),
                code=len(raw) - 128 - json.loads(raw[:128])[1],
                sha=hashlib.sha256(raw).hexdigest(),
                eval_s=statistics.median(times),
                mac=3456
                + 96
                + 576
                + 2304
                + 384
                + 3552 * (m == "exact")
                + 72 * (m == "mirror"),
                scale_mult=24 * (m == "int8"),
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
