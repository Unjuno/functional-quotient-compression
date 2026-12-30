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


def build(seed, k):
    torch.manual_seed(seed)
    base = torch.rand(8, 16).argsort(1)
    task = base.repeat(4, 1)
    ids = torch.rand(32, 16).argsort(1)[:, :k]
    task.scatter_(1, ids, task.gather(1, ids.roll(1, 1)))
    return base, task, ids


def call(net, m, p, ids, x, o):
    if m == "lookup":
        return p[0][o, x]
    v = net.op(o % 8)
    if m == "private":
        v = p[0][o]
    if m in ("mirror", "dense", "patch"):
        mask = ids[o] == x[:, None]
        j = mask.long().argmax(1)
        z = p[0][o, j]
        if m != "patch":
            v = v + mask.any(1, keepdim=True) * (z @ p[1] if m == "mirror" else z)
    h = net.layer(torch.stack([net.emb(x), v], 1))
    y = net.head(h[:, 0])
    if m == "patch":
        return torch.where(mask.any(1), z, y.argmax(1))
    return y


def pack(net, m, p, ids):
    base = (
        b""
        if m == "lookup"
        else b"".join(v.detach().numpy().tobytes() for v in net.parameters())
    )
    ix = (
        ids.numpy().astype("u1").tobytes() if m in ("mirror", "dense", "patch") else b""
    )
    return (
        json.dumps([m, len(base), len(ix), 32, 16, 8, 24, 2, 48]).encode().ljust(128)
        + base
        + ix
        + b"".join(
            v.detach()
            .numpy()
            .astype("u1" if m in ("patch", "lookup") else "f")
            .tobytes()
            for v in p
        )
    )


def load(b):
    m, n, i, *_ = json.loads(b[:128])
    net = None
    if n:
        net = Net("native").eval()
        torch.nn.utils.vector_to_parameters(
            torch.tensor(np.frombuffer(b, "f", n // 4, 128)), net.parameters()
        )
    ids = torch.tensor(np.frombuffer(b, "u1", i, 128 + n)).reshape(32, -1).long()
    b = b[128 + n + i :]
    if m in ("patch", "lookup"):
        p = [torch.tensor(np.frombuffer(b, "u1")).long().reshape(32, -1)]
    else:
        z = torch.tensor(np.frombuffer(b, "f"))
        p = (
            [z[:-48].reshape(32, -1, 2), z[-48:].reshape(2, 24)]
            if m == "mirror"
            else [z.reshape(32, -1, 24) if m == "dense" else z.reshape(32, -1)]
        )
    return net, m, p, ids


@torch.no_grad()
def replay(bank, x, a, b):
    for o in (a, b):
        x = call(*bank, x, o)
        if x.ndim == 2:
            x = x.argmax(1)
    return x


def run(seed, kind):
    k = 2 if kind == "aligned" else 6
    base, task, ids = build(seed, k)
    net = Net("native")
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    x = torch.arange(16).repeat(8)
    o = torch.arange(8).repeat_interleave(16)
    for _ in range(500):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(x, o, o), base.flatten())
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    x = x.repeat(4)
    o = torch.arange(32).repeat_interleave(16)
    a, b, q = torch.cartesian_prod(
        torch.arange(32), torch.arange(32), torch.arange(16)
    ).T
    mid = task[a, q]
    target = task[b, mid]
    rare = (ids[a] == q[:, None]).any(1) | (ids[b] == mid[:, None]).any(1)
    for m, p in [
        ("shared", []),
        ("mirror", [torch.zeros(32, k, 2), torch.randn(2, 24) * 0.2]),
        ("dense", [torch.zeros(32, k, 24)]),
        ("private", [net.op.weight.repeat(4, 1)]),
        ("lookup", [task]),
        ("patch", [task.gather(1, ids)]),
    ]:
        if m in ("mirror", "dense", "private"):
            opt = torch.optim.Adam([v.requires_grad_() for v in p], lr=0.05)
            for _ in range(300):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(
                    call(net, m, p, ids, x, o), task.flatten()
                )
                loss.backward()
                opt.step()
        raw = pack(net, m, p, ids)
        bank = load(raw)
        pred = replay(bank, q, a, b)
        assert torch.equal(pred, replay((net, m, p, ids), q, a, b))
        times = []
        for _ in range(7):
            start = time.perf_counter()
            replay(bank, q, a, b)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((pred == target).float().mean()),
            rare=float((pred[rare] == target[rare]).float().mean()),
            common=float((pred[~rare] == target[~rare]).float().mean()),
            model=len(raw),
            index=json.loads(raw[:128])[2],
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            mac=0 if m == "lookup" else 19584 + 96 * (m == "mirror"),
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
