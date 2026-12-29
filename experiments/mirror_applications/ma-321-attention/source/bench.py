import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
mask = t.ones(6, 6, dtype=t.bool).triu(1)


def logits(x, w):
    q, k, v = (x[:, None, None] @ w).unbind(1)
    return (
        ((q @ k.mT / 8**0.5).masked_fill(mask, -t.inf).softmax(-1) @ v)
        .transpose(1, 2)
        .flatten(2)
    )


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        P = t.nn.Parameter
        if m == "full":
            self.w = P(t.randn(3, 4, 16, 8) / 4)
            return
        self.left = P(t.randn(16, 8) / 4)
        self.core = P(t.randn(4, 8, 4) / 8**0.5)
        self.right = P(t.randn(4, 8) / 2)
        self.head = P(t.randn(3 if m == "free" else 1, 4, 4) / 2)
        if m in ["add", "mirror"]:
            self.role = P(t.full((3, 1, 4), float(m == "mirror")))

    def weights(self):
        if self.m == "full":
            return self.w
        a = self.head.expand(3, 4, 4)
        if self.m == "add":
            a = a + self.role
        if self.m == "mirror":
            a = a * self.role
        return self.left @ (a @ self.core.flatten(1)).reshape(3, 4, 8, 4) @ self.right

    def forward(self, x):
        return logits(x, self.weights())

    def dump(self):
        return (
            json.dumps([self.m, 4, 16, 8, 6]).encode().ljust(128)
            + t.nn.utils.parameters_to_vector(self.parameters())
            .detach()
            .numpy()
            .tobytes()
        )


def load(b):
    f = Model(json.loads(b[:128])[0])
    t.nn.utils.vector_to_parameters(
        t.frombuffer(bytearray(b[128:]), dtype=t.float32), f.parameters()
    )
    return f


def run(seed, kind):
    t.manual_seed(seed)
    teacher = Model("free" if kind == "aligned" else "full").requires_grad_(False)
    if kind == "aligned":
        teacher.head.copy_(
            (t.randn(3, 1, 4) * t.randn(1, 4, 4) + 0.1 * t.randn(3, 4, 4)) / 2
        )
    w = teacher.weights()
    xs = t.randn(200, 12, 6, 16)
    test = t.randn(128, 6, 16)
    ys = logits(xs.flatten(0, 1), w).softmax(-1).reshape(200, 12, 6, 32)
    target = logits(test, w).softmax(-1)

    def nll(y, p):
        return -(y * p.log_softmax(-1)).sum(-1).mean()

    for m in ["full", "tied", "free", "add", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m)
        opt = t.optim.Adam(f.parameters(), lr=0.02)
        start = time.perf_counter()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            nll(y, f(x)).backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = f.dump()
            g = load(b)
            out = g(test)
            assert t.equal(out, f(test))
            collapse = min(
                float(nll(target, h.repeat(1, 1, 4))) for h in out.chunk(4, -1)
            )
            weights = g.weights()
            q, k, v = (test[:, None, None] @ weights).unbind(1)
            scores = q @ k.mT
            forced = weights.clone()
            forced[1] = forced[0]
            times = []
            for _ in range(24):
                start = time.perf_counter()
                g(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nll=float(nll(target, out)),
                collapse=collapse,
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=200,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                tokens=768,
                mac_per_token=4 * (3 * 16 * 8 + 2 * 6 * 8),
                qk=float(nll(target, logits(test, forced))),
                asym=float((scores - scores.mT).norm() / scores.norm()),
                cache=len(t.stack([k, v]).numpy().tobytes()),
                build_macs=0
                if m == "full"
                else 12 * (4 * 32 + 16 * 8 * 4 + 16 * 4 * 8),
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
