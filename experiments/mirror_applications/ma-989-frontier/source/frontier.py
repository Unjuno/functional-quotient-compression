import numpy as np, torch as t, json, sys, time, csv, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["beam", "pca", "neural", "ris", "mirror"]
B = np.exp(2j * np.pi * np.arange(16)[:, None] * np.arange(8) / 16) / np.sqrt(8)
S = 1.0 - 2 * np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def real(x):
    return np.concatenate([x.real, x.imag], 1).astype("f")


def learn(x, seed):
    t.manual_seed(seed)
    net = t.nn.Sequential(t.nn.Linear(16, 4), t.nn.Tanh(), t.nn.Linear(4, 16))
    opt = t.optim.Adam(net.parameters(), lr=0.02)
    u = t.tensor(real(unit(x)))
    for _ in range(120):
        loss = (net(u) - u).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return np.concatenate([p.detach().numpy().flatten() for p in net.parameters()])


def pack(m, v, n):
    b = json.dumps([m, 8, 16, 4, 256, 0.03, 16, 8]).encode().ljust(128) + bytes(3)
    if m in ("pca", "mirror"):
        b += v.astype("<c8").tobytes()
    if m in ("neural", "mirror"):
        b += n.astype("<f4").tobytes()
    return b


def decode(b):
    m = json.loads(b[:128])[0]
    v = (
        np.frombuffer(b[131:259], "<c8").reshape(2, 8)
        if m in ("pca", "mirror")
        else None
    )
    n = np.frombuffer(b[-592:], "<f4") if m in ("neural", "mirror") else None
    return m, v, n


def quant(x):
    return np.round((x.clip(-1, 1) + 1) * 7.5) / 7.5 - 1


def decide(m, v, n, x, snr, L):
    h = x.sum(1)
    a = unit(h)
    if m == "mirror":
        choices = [decide(k, v, n, x, snr, L) for k in modes[:4]]

        def score(c):
            w, s, b, r = c
            return (L - 18 - b - 8 * r) * np.log2(1 + snr * gain(x, w, s))

        j = np.argmax([score(c) for c in choices], 0)
        w, s, b, r = [np.stack(c)[j, np.arange(len(j))] for c in zip(*choices)]
        return w, s, b + 2, r
    s = np.ones((len(x), 8))
    if m == "beam":
        w = B[abs(h @ B.conj().T).argmax(1)]
    if m == "pca":
        c = a @ v.conj().T
        w = unit((quant(c.real) + 1j * quant(c.imag)) @ v)
    if m == "neural":
        c = quant(np.tanh(real(a) @ n[:64].reshape(4, 16).T + n[64:68]))
        z = c @ n[68:132].reshape(16, 4).T + n[132:]
        w = unit(z[:, :8] + 1j * z[:, 8:])
    if m == "ris":
        y = x @ B.conj().T
        j = abs(y[:, :1] + S @ y[:, 1:]).reshape(len(x), -1).argmax(1)
        w = B[j % 16]
        s = S[j // 16]
    return (
        w,
        s,
        np.full(len(x), dict(beam=4, pca=16, neural=16, ris=12)[m]),
        np.full(len(x), int(m == "ris")),
    )


def gain(x, w, s):
    return abs(((x[:, 0] + (x[:, 1:] * s[:, :, None]).sum(1)).conj() * w).sum(1)) ** 2


def run(stage):
    rows = []
    for seed in [989] if stage == "development" else [98901, 98902, 98903]:
        rng = np.random.default_rng(seed)

        def noise():
            return (
                rng.normal(size=(1280, 9, 8)) + 1j * rng.normal(size=(1280, 9, 8))
            ) / np.sqrt(2)

        for kind in ["ula", "iid"]:
            x = (
                unit(noise())
                if kind == "iid"
                else np.exp(
                    1j
                    * (
                        rng.uniform(0, 6.283, (1280, 9, 1))
                        + rng.uniform(0, 6.283, (1280, 9, 1)) * np.arange(8)
                    )
                )
                / np.sqrt(8)
            )
            x[:, 1:] *= 0.15
            obs = x + 0.03 * noise()
            h = obs[:1024].sum(1)
            start = time.perf_counter()
            v = np.linalg.svd(h, full_matrices=False)[2][:2]
            pt = time.perf_counter() - start
            start = time.perf_counter()
            n = learn(h, seed)
            nt = time.perf_counter() - start
            for m in modes:
                b = pack(m, v, n)
                args = decode(b)
                assert b == pack(*args)
                for db in [0, 10, 20]:
                    for L in [128, 512]:
                        snr = 10 ** (db / 10)
                        start = time.perf_counter()
                        for _ in range(3):
                            w, s, bits, r = decide(*args, obs[1024:], snr, L)
                        us = (time.perf_counter() - start) * 1e6 / 768
                        g = gain(x[1024:], w, s)
                        gross = np.log2(1 + snr * g)
                        over = 16 + bits + 8 * r
                        net = gross * (1 - over / L)
                        energy = L * 1e-7 + bits * 2e-8 + 8 * r * 1e-9
                        rows.append(
                            dict(
                                seed=seed,
                                channel=kind,
                                mode=m,
                                db=db,
                                block=L,
                                bytes=len(b),
                                bits=float(bits.mean()),
                                ris_fraction=float(r.mean()),
                                overhead=float(over.mean()),
                                gross=float(gross.mean()),
                                net=float(net.mean()),
                                joules=float(energy.mean()),
                                mbit_j=float(net.sum() * L / energy.sum() / 1e6),
                                train=1024 if m in ["mirror", "pca", "neural"] else 0,
                                test=256,
                                updates=120 if args[2] is not None else 0,
                                fit_s=(nt if args[2] is not None else 0)
                                + (pt if args[1] is not None else 0),
                                us=us,
                                candidates=dict(
                                    beam=16, pca=1, neural=1, ris=4096, mirror=4114
                                )[m],
                                sha256=hashlib.sha256(b).hexdigest(),
                            )
                        )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            *[
                np.mean(
                    [
                        [v[h] for h in ["bytes", "bits", "net", "mbit_j", "us"]]
                        for v in rows
                        if v["mode"] == m
                        and v["channel"] == k
                        and v["block"] == 128
                        and v["db"] == 10
                    ],
                    0,
                )
                .round(5)
                .tolist()
                for k in ["ula", "iid"]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
