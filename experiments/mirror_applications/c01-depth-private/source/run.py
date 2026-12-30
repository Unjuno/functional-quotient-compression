import sys, copy, hashlib, json, csv, time, statistics
from pathlib import Path
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)


def rotate(x, t):
    a, b = x[..., :2].unbind(-1)
    c, s = t.cos(), t.sin()
    return torch.cat([torch.stack([a * c - b * s, b * c + a * s], -1), x[..., 2:]], -1)


class View(nn.Module):
    def __init__(self, f, m):
        super().__init__()
        self.f = f
        if m in ("rotate", "both"):
            self.theta = nn.Parameter(torch.zeros(2))
        if m == "gain1":
            self.g = nn.Parameter(torch.ones(16))
        if m in ("rank1", "rank2", "both", "gain1"):
            r = 2 if m == "rank2" else 1
            self.a = nn.Parameter(torch.randn(16, r) * 0.1)
            self.b = nn.Parameter(torch.zeros(r, 16))

    def forward(self, x):
        y = (
            rotate(self.f(rotate(x, self.theta[0])), self.theta[1])
            if hasattr(self, "theta")
            else self.f(x)
        )
        if hasattr(self, "g"):
            y = y * self.g
        return y + (x @ self.a) @ self.b if hasattr(self, "a") else y


def make(m, n):
    f = GPT(
        GPTConfig(
            block_size=32,
            vocab_size=n,
            n_layer=2,
            n_head=1,
            n_embd=16,
            bias=False,
            dropout=0.0,
        )
    )
    if m != "independent":
        base = f.transformer.h[0].mlp
        for b in f.transformer.h:
            b.mlp = View(base, m)
    return f


def serialize(f, m, alpha):
    header = json.dumps(
        [m, alpha, [[n, list(p.shape)] for n, p in f.named_parameters()]]
    ).encode()
    assert len(header) <= 2048
    return header.ljust(2048) + b"".join(
        p.detach().numpy().tobytes() for p in f.parameters()
    )


def restore(raw):
    m, alpha, shapes = json.loads(raw[:2048])
    f = make(m, len(alpha)).eval().requires_grad_(False)
    i = 2048
    for (name, p), (key, shape) in zip(f.named_parameters(), shapes, strict=True):
        assert name == key and list(p.shape) == shape
        j = i + 4 * p.numel()
        p.copy_(torch.frombuffer(bytearray(raw[i:j]), dtype=torch.float32).view_as(p))
        i = j
    assert i == len(raw)
    return f


def run(seed, dev, p):
    raw = Path("/tmp/ma890.txt").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
    )
    alpha = sorted(set(raw))
    x = torch.tensor([alpha.index(a) for a in raw])
    train = x[: len(x) * 8 // 10].unfold(0, 33, 1)
    test = train if dev else x[len(x) * 9 // 10 :].unfold(0, 33, 1)
    torch.manual_seed(seed)
    t = test[torch.randint(len(test), (8 if dev else 256,))]
    batches = torch.randint(len(train), (5 if dev else 300, 16))
    for m in p["controls"]:
        torch.manual_seed(seed + 100)
        f = make(m, len(alpha))
        opt = torch.optim.AdamW(f.parameters(), lr=0.005)
        start = time.perf_counter()
        for i in batches:
            b = train[i]
            loss = f(b[:, :32], b[:, 1:].contiguous())[1]
            opt.zero_grad()
            loss.backward()
            opt.step()
        fit = time.perf_counter() - start
        data = serialize(f, m, alpha)
        g = restore(data)
        a = t[:, :32]
        assert torch.equal(g(a)[0], f.eval()(a)[0])
        loss = g(a, t[:, 1:].contiguous())[1].item()
        g(a[:32])
        times = []
        for _ in range(31):
            start = time.perf_counter()
            g(a[:32])
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            mode=m,
            nll=loss,
            model=len(data),
            fit_s=fit,
            eval_s=statistics.median(times),
            sha=hashlib.sha256(data).hexdigest(),
        )


if __name__ == "__main__":
    p = json.loads(Path("PROTOCOL.json").read_text())
    stage = sys.argv[1]
    rows = [r for seed in p[stage] for r in run(seed, stage == "development", p)]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
