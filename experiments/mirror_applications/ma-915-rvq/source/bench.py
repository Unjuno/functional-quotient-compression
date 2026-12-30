import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


from scipy.io import wavfile
from scipy.fft import dct
import os, functools


def mfcc(path):
    rate, a = wavfile.read(path)
    assert rate == 8000
    x = np.lib.stride_tricks.sliding_window_view(a.astype(float) / 32768, 200)[::80]
    power = abs(np.fft.rfft(x * np.hanning(200), 256)) ** 2
    f = 2595 * np.log10(1 + np.linspace(0, 4000, 129) / 700)
    bank = np.maximum(0, 1 - abs(f[:, None] * 27 / f[-1] - np.arange(1, 27)))
    return torch.tensor(
        dct(np.log((power @ bank).clip(1e-8)), norm="ortho")[:, :13],
        dtype=torch.float32,
    )


@functools.lru_cache(None)
def data(dev, kind):
    root = Path(os.environ["FSDD"])
    names = sorted({p.stem.split("_")[1] for p in root.glob("*.wav")})
    assert len(names) == 6

    def files(s, ds, rs):
        return [mfcc(root / f"{d}_{s}_{r}.wav") for d in ds for r in rs]

    tr = torch.stack(
        [torch.cat(files(s, range(8), range(15, 50)))[:6000] for s in names]
    )
    test = [
        files(
            s,
            range(8) if kind == "aligned" else range(8, 10),
            range(5, 15) if dev else range(5),
        )
        for s in names
    ]
    return tr, [(torch.cat(l), [len(x) for x in l]) for l in test]


def fit(t):
    out = []
    for _ in range(2):
        b = t[torch.randperm(len(t))[:16]].clone()
        for _ in range(12):
            i = torch.cdist(t, b).argmin(1)
            n = torch.bincount(i, minlength=16)[:, None]
            b = torch.where(
                n > 0, torch.zeros_like(b).index_add_(0, i, t) / n.clamp_min(1), b
            )
        t = t - b[torch.cdist(t, b).argmin(1)]
        out.append(b)
    return torch.stack(out)


def params(m, p, s):
    if m == "private":
        return p[0][s], 0, 1
    if m == "shared":
        return p[0], 0, 1
    if m == "rank2":
        return p[0], p[1][s] @ p[2], 1
    return p[0], p[1][s], p[2][s] if m == "scale" else 1


def codec(m, p, s, x, lens):
    s = (s + int(m == "wrong")) % 6
    b, u, v = params(m, p, s)
    z = (x - u) / v
    i = torch.cdist(z, b[0]).argmin(1)
    j = torch.cdist(z - b[0, i], b[1]).argmin(1)
    raw = bytes([s]) * len(lens) + (16 * i + j).byte().numpy().tobytes()
    b, u, v = params(m, p, raw[0])
    k = torch.tensor(list(raw[len(lens) :]))
    return (b[0, k // 16] + b[1, k % 16]) * v + u, len(raw)


def run(seed, kind):
    tr, test = data(seed == 915000, kind)
    torch.manual_seed(seed)
    t = tr[:, torch.randperm(tr.size(1))[:2048]]
    mu = t.mean(1)
    sd = t.std(1)
    a, b, v = torch.linalg.svd(mu, full_matrices=False)
    for m in ["mirror", "shared", "private", "scale", "rank2", "wrong"]:
        start = time.perf_counter()
        torch.manual_seed(seed)
        p = dict(
            mirror=[mu],
            wrong=[mu],
            rank2=[a[:, :2] * b[:2], v[:2]],
            scale=[mu, sd],
            shared=[],
            private=[],
        )[m]
        u = p[0] @ p[1] if m == "rank2" else mu
        z = t if m in ("shared", "private") else t - u[:, None]
        if m == "scale":
            z = z / sd[:, None]
        book = (
            torch.stack([fit(y) for y in z]) if m == "private" else fit(z.flatten(0, 1))
        )
        fit_s = time.perf_counter() - start
        raw = pack(book, *p)
        q = load(raw)
        res, e = timed(lambda: [codec(m, q, s, *x) for s, x in enumerate(test)])
        out = torch.cat([y for y, n in res])
        x = torch.cat([y for y, l in test])
        means = torch.stack(
            [y.mean(0) for (z, _), (_, l) in zip(res, test) for y in z.split(l)]
        )
        ref = torch.arange(6).repeat_interleave(len(means) // 6)
        sim = torch.nn.functional.cosine_similarity(
            (means - mu.mean(0))[:, None, 1:], (mu - mu.mean(0))[None, :, 1:], dim=-1
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - x)[:, 1:].norm(dim=1).mean() * 10 * 2**0.5 / np.log(10)),
            cos=float(sim[torch.arange(len(means)), ref].mean()),
            acc=float((sim.argmax(1) == ref).float().mean()),
            model=len(raw),
            wire=sum(n for y, n in res),
            frames=len(x),
            fit_s=fit_s,
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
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
