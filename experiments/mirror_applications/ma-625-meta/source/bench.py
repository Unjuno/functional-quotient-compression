import torch, time, statistics, json, sys, csv, hashlib, numpy as np, math
from pathlib import Path
from torch import nn

torch.set_num_threads(1)
rand = torch.randn
noise = 0.15


def features(x, w, b):
    return (x @ w).tanh() @ b


def posterior(h, y):
    k = h.size(-1)
    cov = torch.linalg.inv(torch.eye(k) + h.mT @ h / noise**2)
    mean = cov @ h.mT @ y / noise**2
    return mean.squeeze(-1), cov


def code(m, h, y):
    u, s = posterior(h, y)
    if m == "point":
        return u
    if m == "diagonal":
        return torch.cat([u, s.diagonal(dim1=1, dim2=2)], 1)
    i, j = torch.tril_indices(h.size(-1), h.size(-1))
    return torch.cat([u, s[:, i, j]], 1)


def unpack(m, z, k):
    u = z[:, :k]
    if m == "point":
        return u, None
    if m == "diagonal":
        return u, torch.diag_embed(z[:, k:])
    i, j = torch.tril_indices(k, k)
    s = torch.zeros(len(z), k, k)
    s[:, i, j] = s[:, j, i] = z[:, k:]
    return u, s


def cnp():
    return nn.ModuleList(
        [
            nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, d))
            for n, d in [(5, 32), (36, 2)]
        ]
    )


def predict(m, x, bank, state):
    if m == "cnp":
        y = bank(torch.cat([x, state[:, None].expand(-1, x.size(1), -1)], -1))
        return y[:, :, 0], nn.functional.softplus(y[:, :, 1]) + 1e-5
    h = features(x, *bank)
    u, s = state
    return (h * u[:, None]).sum(-1), torch.full_like(
        h[:, :, 0], noise**2
    ) if s is None else ((h @ s) * h).sum(-1).clamp_min(0) + noise**2


def nll(mu, var, y):
    return 0.5 * ((mu - y).square() / var + torch.log(2 * math.pi * var)).mean()


def pack(m, bank, z):
    parts = list(bank.parameters()) if m == "cnp" else bank
    raw = json.dumps(
        [m, 4, 12, z.size(1), noise, [list(v.shape) for v in parts]]
    ).encode().ljust(128) + b"".join(v.detach().numpy().tobytes() for v in parts)
    return raw, z.detach().numpy().tobytes()


def load(raw, data):
    m, _, _, l, _, shapes = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(data, "f")).reshape(-1, l)
    p = torch.tensor(np.frombuffer(raw, "f", offset=128))
    if m == "cnp":
        net = cnp().requires_grad_(False)
        nn.utils.vector_to_parameters(p, net.parameters())
        return net[1], z
    bank = [
        v.reshape(s) for v, s in zip(p.split([int(np.prod(s)) for s in shapes]), shapes)
    ]
    return bank, unpack(m, z, bank[1].size(1))


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(4, 12) / 2
    b = torch.linalg.qr(rand(12, 4)).Q / 2
    full = torch.eye(12) / 12**0.5

    def sample(n, l):
        x = rand(n, l, 4)
        h = features(x, w, b if kind == "aligned" else full)
        y = h @ rand(n, h.size(-1), 1) + noise * rand(n, l, 1)
        return x[:, :8], y[:, :8], x[:, 8:], y[:, 8:, 0]

    x, y, q, t = sample(256, 40)
    for m in ["point", "diagonal", "mirror", "full", "rankone", "cnp"]:
        if m == "cnp":
            net = cnp()
            opt = torch.optim.Adam(net.parameters(), lr=0.003)
            for _ in range(800):
                a, c, d, e = sample(64, 16)
                z = net[0](torch.cat([a, c], -1)).mean(1)
                opt.zero_grad()
                loss = nll(*predict(m, d, net[1], z), e)
                loss.backward()
                opt.step()
            net.requires_grad_(False)
            z = net[0](torch.cat([x, y], -1)).mean(1)
            bank = net

            # Store context encoder as well in the model record below.
        else:
            bank = [
                w,
                full
                if m == "full"
                else torch.diag(b.square().sum(1).sqrt())
                if m == "rankone"
                else b,
            ]
            z = code(m, features(x, *bank), y)
        raw, data = pack(m, bank, z)
        decoder, state = load(raw, data)

        mu, var = predict(m, q, decoder, state)
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            predict(m, q, decoder, state)
            ts.append(time.perf_counter() - start)
        k = 0 if m == "cnp" else bank[1].size(1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(nll(mu, var, t)),
            coverage=float(((mu - t).abs() <= 1.644854 * var.sqrt()).float().mean()),
            rmse=float((mu - t).square().mean().sqrt()),
            model=len(raw),
            code=len(data) // 256,
            sha=hashlib.sha256(raw + data).hexdigest(),
            eval_s=statistics.median(ts),
            mac=1216
            if m == "cnp"
            else 48 + 12 * k + k + (k * k + k if m != "point" else 0),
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
