import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def predict(x, w, r, b=0, g=0):
    a = (x @ r + b).softmax(-1)
    return ((x[:, :, None, None, :] @ w).squeeze(-2) * (1 + g) * a[..., None]).sum(2)


class Model(t.nn.Module):
    def __init__(self, m, w, r):
        super().__init__()
        self.m = m
        self.register_buffer("w", w)
        self.register_buffer("r", r)
        p = t.nn.Parameter
        if m == "shared":
            return
        if m == "private":
            self.codes = p(t.zeros(32, 132))
            return
        self.codes = p(0.1 * t.randn(32, 4 if m == "split" else 2))
        if m != "gain":
            self.route = p(0.1 * t.randn(2, 4))
        if m != "route":
            self.gain = p(0.1 * t.randn(2, 16))

    def forward(self, x):
        if self.m == "shared":
            return predict(x, self.w, self.r)
        z = self.codes
        if self.m == "private":
            return predict(
                x, self.w + z[:, 4:].reshape(32, 1, 4, 8, 4), self.r, z[:, None, :4]
            )
        b = 0 if self.m == "gain" else (z[:, :2] @ self.route)[:, None]
        g = 0 if self.m == "route" else (z[:, -2:] @ self.gain).reshape(32, 1, 4, 4)
        return predict(x, self.w, self.r, b, g)

    def dump(self):
        h = json.dumps([self.m, 32, 4, 8, 4]).encode().ljust(128)
        return h + b"".join(
            v.detach().numpy().tobytes() for v in self.state_dict().values()
        )

    def message(self, i):
        if self.m == "shared":
            return b""
        return (
            json.dumps([self.m, i]).encode().ljust(16)
            + self.codes[i].detach().numpy().tobytes()
        )


def load(b):
    f = Model(json.loads(b[:128])[0], t.empty(4, 8, 4), t.empty(8, 4))
    data = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    for v in f.state_dict().values():
        v.copy_(data[: v.numel()].reshape_as(v))
        data = data[v.numel() :]
    assert not data.numel()
    return f


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(4, 8, 4) / 8**0.5
    r = t.randn(8, 4) / 8**0.5
    z = t.randn(32, 2)
    other = t.randn_like(z)
    b = (z @ t.randn(2, 4) * 0.7)[:, None]
    g = ((z if kind == "aligned" else other) @ t.randn(2, 16) * 0.35).reshape(
        32, 1, 4, 4
    )
    xs = t.randn(200, 32, 16, 8)
    test = t.randn(32, 256, 8)
    ys = t.stack([predict(x, w, r, b, g) for x in xs])
    y = predict(test, w, r, b, g)
    for m in ["shared", "route", "gain", "split", "private", "mirror"]:
        t.manual_seed(seed + 10000)
        f = Model(m, w, r)
        start = time.perf_counter()
        if m != "shared":
            opt = t.optim.Adam(f.parameters(), lr=0.04)
            start = time.perf_counter()
            for x, target in zip(xs, ys):
                opt.zero_grad()
                (f(x) - target).square().mean().backward()
                opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            payload = f.dump()
            model = load(payload)
            out = model(test)
            assert t.equal(out, f(test))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                model(test)
                times.append(time.perf_counter() - start)
            msg = len(model.message(0))
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=float((out - y).square().sum() / y.square().sum()),
                model=len(payload),
                shared=len(payload) - 32 * max(0, msg - 16),
                refresh=msg,
                sha=hashlib.sha256(payload).hexdigest(),
                updates=0 if m == "shared" else 200,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=8192,
                mac_per_example=176,
                code_mac_per_client=dict(route=8, gain=32, mirror=40, split=40).get(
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
