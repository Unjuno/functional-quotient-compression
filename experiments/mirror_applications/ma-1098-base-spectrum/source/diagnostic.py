"""Post-hoc oracle lower bound only, no tuning or deployment."""

import spectrum as s
import audit as a
import json
from pathlib import Path


def measure(mod, seed):
    t = s.t
    t.manual_seed(seed)
    x, y = s.load_digits(return_X_y=True)
    i, _ = s.train_test_split(
        range(len(x)), test_size=0.3, stratify=y, random_state=seed
    )
    train = t.tensor(x[i]) / 16
    y = t.tensor(y[i])
    labels = (t.arange(10)[:, None] == y).double()
    net = t.nn.Sequential(
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 64),
        t.nn.ReLU(),
        t.nn.Linear(64, 1),
    )
    b = s.fit(list(net.parameters()), lambda: net(train).flatten(), (y % 2).double())
    p = [
        t.zeros(10, 64, 4, requires_grad=True),
        (t.randn(10, 4, 64) / 8).requires_grad_(),
    ]
    pair = s.fit(p, lambda: s.pred(b, train, p[0] @ p[1]), labels)
    d = pair[0] @ pair[1]
    if mod == 96:
        payload = a.pack("native", b, pair)
        ref = next(
            r
            for r in json.loads(
                Path("../ma-1096-natural-lora/runs/fresh.json").read_text()
            )
            if r["seed"] == seed
        )["rows"][1]
        w = d[:6].mean(0)
    else:
        payload = s.pack("rank4", seed, b, pair)
        ref = next(
            r
            for r in json.loads(Path("runs/fresh.json").read_text())
            if r["seed"] == seed and r["method"] == "rank4"
        )
        w = b[2]
    assert s.hashlib.sha256(payload).hexdigest() == ref["sha256"]
    u, _, v = s.canon(w, 8)
    h = d[6:]

    def err(z):
        return float(((h - z).flatten(1).norm(dim=1) / h.flatten(1).norm(dim=1)).mean())

    return dict(
        seed=seed,
        output=err(u @ (u.T @ h)),
        input=err((h @ v.T) @ v),
        dense=err(u @ (u.T @ h @ v.T) @ v),
        rank2=err((lambda l, r, q: (l * r[:, None]) @ q)(*s.canon(h, 2))),
    )


if __name__ == "__main__":
    rows = [measure(m, 100 * (1000 + m) + i) for m in (96, 98) for i in (1, 2, 3)]
    Path("runs/oracle.json").write_text(json.dumps(rows, indent=2))
