import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


class Model(t.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        P = t.nn.Parameter
        self.r = P(t.randn(16, 4) / 4)
        self.w = P(t.randn(2, 4 if m == "full" else 1, 16, 16) / 4)
        if m in ["mirror", "rank", "boft"]:
            a = t.zeros(4, 2, 32)
            if m != "boft":
                a[:, 0].normal_(0, 0.25)
            self.a = P(a)

    def transform(self, h, j):
        if not hasattr(self, "a"):
            return h
        a, b = self.a[j].unbind(1)
        if self.m == "rank":
            return h + t.bmm(
                t.bmm(h[:, None], a.reshape(-1, 16, 2)), b.reshape(-1, 2, 16)
            ).squeeze(1)
        if self.m == "mirror":
            z = t.einsum("ngi,ngij->ngj", h.reshape(-1, 8, 2), a.reshape(-1, 8, 2, 2))
            z = z.transpose(1, 2).reshape(-1, 8, 2)
            return h + t.einsum("ngi,ngij->ngj", z, b.reshape(-1, 8, 2, 2)).flatten(1)
        for k in range(4):
            d = 2**k
            u, v = h.reshape(-1, 8 // d, 2, d).unbind(2)
            angle = a[:, 8 * k : 8 * k + 8].reshape_as(u)
            g = 1 + b[:, 8 * k : 8 * k + 8].reshape_as(u)
            c, s = g * angle.cos(), g * angle.sin()
            h = t.stack([u * c - v * s, u * s + v * c], 2).flatten(1)
        return h

    def forward(self, x, role=None):
        p, j = (x @ self.r).softmax(-1).max(-1)
        if role is not None:
            j = t.full_like(j, role)
        k = j if self.m == "full" else t.zeros_like(j)
        h = t.bmm(x[:, None], self.w[0, k]).squeeze(1).relu()
        return p[:, None] * t.bmm(self.transform(h, j)[:, None], self.w[1, k]).squeeze(
            1
        ), j

    def dump(self):
        return (
            json.dumps([self.m, 4, 16, 4]).encode().ljust(128)
            + t.nn.utils.parameters_to_vector(self.parameters())
            .detach()
            .numpy()
            .tobytes()
        )


def load(b):
    model = Model(json.loads(b[:128])[0])
    t.nn.utils.vector_to_parameters(
        t.frombuffer(bytearray(b[128:]), dtype=t.float32), model.parameters()
    )
    return model


def run(seed, kind):
    t.manual_seed(seed)
    teacher = Model("full").requires_grad_(False)
    if kind == "aligned":
        teacher.w.mul_(0.25).add_(t.randn(2, 1, 16, 16) / 4)
    x = t.randn(240, 96, 16)
    test = t.randn(1024, 16)
    ys = [teacher(a)[0] for a in x]
    target = teacher(test)[0]
    for m in ["full", "boft", "tied", "rank", "mirror"]:
        t.manual_seed(seed + 10000)
        net = Model(m)
        opt = t.optim.Adam(net.parameters(), lr=0.01)
        start = time.perf_counter()
        for a, y in zip(x, ys):
            opt.zero_grad()
            (net(a)[0] - y).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            b = net.dump()
            f = load(b)
            pred, j = f(test)
            assert all(t.equal(a, d) for a, d in zip(net(test), (pred, j)))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                f(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float((pred - target).square().sum() / target.square().sum()),
                collapse=min(
                    float(
                        (f(test, r)[0] - target).square().sum() / target.square().sum()
                    )
                    for r in range(4)
                ),
                peak_share=float(j.bincount().max() / len(j)),
                paths=int(j.unique(dim=0).size(0)),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=240,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=1024,
                mac_per_example=576 + 64 * int(m in ["rank", "mirror"]),
                router_macs=64,
                boft_mults=192 * int(m == "boft"),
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
