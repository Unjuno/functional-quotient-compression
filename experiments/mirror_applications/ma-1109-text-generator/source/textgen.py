from spectrum import (
    t,
    fit,
    load_digits,
    train_test_split,
    loss,
    now,
    Path,
    json,
    csv,
    sys,
    hashlib,
)
from itertools import combinations
import torch.nn as nn

t.set_default_dtype(t.float32)
words = "zero one two three four five six seven eight nine".split()


def prompts(pairs):
    return [f"detect digit {words[i]} or {words[j]}" for i, j in pairs]


def parse(strings, vocab):
    out = []
    for s in strings:
        a, b, c, d, e = s.split()
        if (a, b, d) != ("detect", "digit", "or"):
            raise ValueError(s)
        out.append([vocab.index(c), vocab.index(e)])
    return t.tensor(out)


def partitions():
    pairs = list(combinations(range(10), 2))
    return [
        [p for p in pairs if ((p[1] - p[0]) in (1, 9)) == held]
        for held in (False, True)
    ]


class Gen(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.embed = nn.Embedding(10, 12)
        self.hidden = (
            nn.Identity()
            if m == "direct"
            else nn.Sequential(nn.Linear(12, 16), nn.Tanh())
        )
        self.out = nn.Linear(
            12 if m == "direct" else 16, dict(view=8, dense=64, film=128).get(m, 256)
        )
        if m in ("view", "dense"):
            self.u = nn.Parameter(t.randn(64, 8) / 8)
            self.v = nn.Parameter(t.randn(8, 64) / 8)

    def forward(self, ids):
        h = self.out(self.hidden(self.embed(ids).mean(1)))
        if self.m == "film":
            return h.chunk(2, -1)
        if self.m in ("view", "dense"):
            return (
                self.u
                @ (t.diag_embed(h) if self.m == "view" else h.reshape(-1, 8, 8))
                @ self.v
            )
        l, r = h.reshape(-1, 2, 2, 64).unbind(1)
        return l.mT @ r


def predict(b, x, d):
    w, a, v, c, o, e = b
    z = (x @ w.T + a).relu()
    if isinstance(d, tuple):
        h = (z @ v.T + c) * (1 + d[0][:, None]) + d[1][:, None]
    else:
        h = z @ (v + d).mT + c
    return (h.relu() @ o.T + e).squeeze(-1)


def pack(b, net):
    xs = b + list(net.parameters())
    h = json.dumps(
        dict(
            method=net.m,
            words=words,
            grammar="detect digit X or Y",
            scale=16,
            arch="pair-v1",
            shapes=[list(x.shape) for x in xs],
        )
    ).encode()
    assert len(h) <= 512
    return h.ljust(512) + b"".join(x.detach().numpy().tobytes() for x in xs)


def read(blob):
    h = json.loads(blob[:512])
    sh = h["shapes"]
    v = t.frombuffer(bytearray(blob[512:]), dtype=t.float32)
    xs = [
        x.reshape(s) for x, s in zip(v.split([int(t.tensor(s).prod()) for s in sh]), sh)
    ]
    net = Gen(h["method"]).requires_grad_(False)
    net.load_state_dict(dict(zip(net.state_dict(), xs[6:])))
    return xs[:6], net, h["words"]


def run(seed):
    t.manual_seed(seed)
    x, y = load_digits(return_X_y=True)
    i, j = train_test_split(range(len(x)), test_size=0.3, stratify=y, random_state=seed)
    x = t.tensor(x, dtype=t.float32) / 16
    y = t.tensor(y)
    net = nn.Sequential(
        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
    )
    start = now()
    b = fit(list(net.parameters()), lambda: net(x[i]).flatten(), (y[i] % 2).float())
    base = now() - start
    train, test = partitions()
    ids = parse(prompts(train), words)
    labels = (ids[:, :, None] == y).any(1).float()
    pos = (1 - labels[:, i]).sum(1) / labels[:, i].sum(1)
    batches = t.tensor(i)[t.randint(len(i), (300, 64))]
    target = (t.tensor(test)[:, :, None] == y[j]).any(1)
    rows = []
    for m in ["factor", "direct", "film", "dense", "view"]:
        t.manual_seed(seed + 1)
        g = Gen(m)
        opt = t.optim.Adam(g.parameters(), lr=0.003)
        start = now()
        for idx in batches:
            opt.zero_grad()
            loss(
                predict(b, x[idx], g(ids)), labels[:, idx], pos_weight=pos[:, None]
            ).backward()
            opt.step()
        elapsed = now() - start
        blob = pack(b, g)
        start = now()
        bb, model, vocab = read(blob)
        cold = now() - start
        for wrong in [False, True] if m == "view" else [False]:
            texts = prompts(
                [((a + 3) % 10, (c + 3) % 10) for a, c in test] if wrong else test
            )
            start = now()
            for _ in range(50):
                d = model(parse(texts, vocab))
            generation = (now() - start) / 50
            testx = x[j]
            start = now()
            for _ in range(10):
                logits = predict(bb, testx, d)
            wall = (now() - start) / 10
            with t.no_grad():
                assert t.equal(logits, predict(b, testx, g(parse(texts, words))))

            def score(q):
                return (
                    sum(
                        (q * (target == c)).sum(1) / (target == c).sum(1)
                        for c in (0, 1)
                    )
                    / 2
                )

            nll = score(loss(logits, target.float(), reduction="none"))
            acc = score((logits > 0) == target)
            rows.append(
                dict(
                    seed=seed,
                    method="wrong" if wrong else m,
                    accuracy=acc.mean().item(),
                    nll=nll.mean().item(),
                    bytes=len(blob),
                    requests=sum(len(s.encode()) for s in texts),
                    base_s=base,
                    fit_s=elapsed,
                    cold_s=cold,
                    generation_s=generation,
                    warm_s=wall,
                    mac=8256,
                    updates=300,
                    examples=300 * 64 * 35,
                    test=len(j),
                    task_nll=json.dumps(nll.tolist()),
                    sha256=hashlib.sha256(blob).hexdigest(),
                )
            )
    return rows


def decision(rows):
    def avg(m, k="nll"):
        a = [r[k] for r in rows if r["method"] == m]
        return sum(a) / len(a)

    if avg("factor", "accuracy") < 0.70:
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if avg("view")
        <= min(
            avg("film") - 0.01,
            avg("direct") - 0.01,
            avg("factor") + 0.02,
            avg("dense") + 0.02,
            avg("wrong") - 0.05,
        )
        and avg("view", "bytes") < avg("factor", "bytes")
        else "FAIL"
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
