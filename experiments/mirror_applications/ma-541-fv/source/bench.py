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


def pack(m, net, s):
    return (
        json.dumps([m, *s.shape, 16, 24, 2, 48]).encode().ljust(128)
        + s.numpy().astype("u1").tobytes()
        + (
            net.numpy().astype("u1").tobytes()
            if m == "table"
            else b"".join(p.detach().numpy().tobytes() for p in net.parameters())
        )
    )


def load(b):
    m, n, l, *_ = json.loads(b[:128])
    s = torch.tensor(np.frombuffer(b, "u1", n * l, 128)).long().reshape(n, l)
    b = b[128 + n * l :]
    if m == "table":
        return torch.tensor(np.frombuffer(b, "u1")).long().reshape(8, 16), s
    model = Net(m)
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(b, "f")), model.parameters()
    )
    return model.eval(), s


@torch.no_grad()
def replay(net, s):
    x = torch.arange(16).repeat(len(s))
    for j, row in enumerate(s.T):
        o = row.repeat_interleave(16)
        x = (
            net[o, x]
            if torch.is_tensor(net)
            else net(x, o, torch.full_like(x, j)).argmax(1)
        )
    return x


def run(seed, kind):
    torch.manual_seed(seed)
    task = torch.rand(8, 16).argsort(1)
    s = torch.cartesian_prod(torch.arange(8), torch.arange(8))
    if kind == "stress":
        s = torch.cat([s, (s + 1) % 8], 1)
    y = replay(task, s)
    mask = y != replay(task, s.flip(1))
    x = torch.arange(16).repeat(8)
    o = torch.arange(8).repeat_interleave(16)
    for m in ["native", "time", "mirror", "reverse", "table"]:
        if m == "table":
            net = task
        elif m != "reverse":
            torch.manual_seed(seed + 1)
            net = Net(m)
            opt = torch.optim.Adam(net.parameters(), lr=0.005)
            for _ in range(500):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(
                    net(x, o, torch.randint(2, (128,))), task.flatten()
                )
                loss.backward()
                opt.step()
        raw = pack(
            "mirror" if m == "reverse" else m, net, s.flip(1) if m == "reverse" else s
        )
        bank, sched = load(raw)
        pred = replay(bank, sched)
        assert torch.equal(pred, replay(net if m == "table" else net.eval(), sched))
        times = []
        for _ in range(7):
            start = time.perf_counter()
            replay(bank, sched)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((pred == y).float().mean()),
            order=float((pred[mask] == y[mask]).float().mean()),
            sensitive=int(mask.sum()),
            model=len(raw),
            schedule=s.numel(),
            operator=128
            if m == "table"
            else 512
            if m in ("mirror", "reverse")
            else 768,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            mac=0
            if m == "table"
            else s.shape[1]
            * (
                2 * (4 * 24 * 24 + 2 * 24 * 48)
                + 2 * 4 * 24
                + 24 * 16
                + 96 * (m in ("mirror", "reverse"))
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
