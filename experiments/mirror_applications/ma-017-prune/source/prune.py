from roles import Net, rot, t, nn
import itertools, io, csv, json, time, sys, hashlib
from pathlib import Path


class Bank(Net):
    def __init__(self, m, seed):
        super().__init__(m if m == "full" else "tie", seed)
        self.method = m
        if m in ["tie", "full"]:
            return
        self.register_buffer(
            "dispatch",
            t.arange(9, dtype=t.uint8) // 3
            if m == "row"
            else t.arange(9, dtype=t.uint8),
        )
        self.angles = nn.Parameter(t.zeros(3 if m == "row" else 9))

    def forward(self, x, r, i, j):
        y = super().forward(x, r, i, j)
        if self.method in ["tie", "full"]:
            return y
        a = self.angles[self.dispatch[3 * i + j].long()]
        if self.method == "gate":
            return y * (1 + a[:, None])
        return rot(y, a)


def choice(cost, fixed):
    groups = [(0, 1, 2)] if fixed else list(itertools.combinations(range(9), 3))
    ids = t.tensor(groups)
    errors, where = cost.T[ids].min(1)
    best = errors.sum(1).argmin()
    return ids[best], where[best].byte()


@t.no_grad()
def prune(model, inputs, target, fixed):
    x, r, i, j = inputs
    y = Net.forward(model, *inputs)
    cost = t.stack(
        [((rot(y, a.expand(len(y))) - target) ** 2).mean(1) for a in model.angles], 1
    )
    table = t.stack([cost[3 * i + j == k].sum(0) for k in range(9)])
    ids, dispatch = choice(table, fixed)
    model.angles = nn.Parameter(model.angles[ids].clone())
    model.dispatch = dispatch.clone()


def world(seed, kind):
    teacher = Net("mirror" if kind == "aligned" else "full", seed)
    if kind == "aligned":
        teacher.p.data.uniform_(-1, 1)

    @t.no_grad()
    def sample(n):
        x = t.randn(n, 16)
        r = t.randn(n, 4)
        i, j = t.randint(3, (2, n))
        return (x, r, i, j), teacher(x, r, i, j)

    cal = sample(2304)
    test, y = sample(4608)
    for m in ["tie", "gate", "full", "row", "nine", "fixed", "prune"]:
        model = Bank(m, seed + 100)
        t.manual_seed(seed + 200)
        start = time.perf_counter()
        prune_s = 0
        for step in range(600):
            if step == 400 and m in ["fixed", "prune"]:
                stamp = time.perf_counter()
                prune(model, *cal, m == "fixed")
                prune_s = time.perf_counter() - stamp
            if step in [0, 400]:
                opt = t.optim.Adam(model.parameters(), lr=0.003)
            inputs, target = sample(128)
            opt.zero_grad()
            nn.functional.mse_loss(model(*inputs), target).backward()
            opt.step()
        train = time.perf_counter() - start
        buf = io.BytesIO()
        t.save((m, model.state_dict()), buf)
        mode, state = t.load(io.BytesIO(buf.getvalue()), weights_only=True)
        net = Bank(mode, 0)
        if m in ["fixed", "prune"]:
            net.angles = nn.Parameter(t.zeros(3))
        net.load_state_dict(state)
        with t.no_grad():
            assert t.equal(net(*test), model(*test))
            start = time.perf_counter()
            mse = float(nn.functional.mse_loss(net(*test), y))
            wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            mse=mse,
            bytes=buf.tell(),
            train_s=train,
            prune_s=prune_s,
            eval_s=wall,
            macs=1040,
            steps=600,
            examples=76800,
            sha=hashlib.sha256(buf.getvalue()).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = []
    for seed in [17000] if stage == "development" else [17011, 17012, 17013]:
        for kind in ["aligned", "private"]:
            for r in world(seed, kind):
                rows.append(r)
                print(kind, r["mode"], r["mse"], flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
