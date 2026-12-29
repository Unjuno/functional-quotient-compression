import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def view(x, a, m):
    if m == "gain":
        return x * (1 + a.repeat_interleave(2))
    if m != "mirror":
        return x
    u, v = x[..., ::2], x[..., 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


def dump(m, w, v, a):
    return (
        json.dumps([m, 64, 128, 16, 64, 0.5, 4]).encode().ljust(128)
        + t.cat([w.flatten(), v.flatten(), a]).detach().numpy().tobytes()
    )


def load(b):
    m = json.loads(b[:128])[0]
    z = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return m, z[:8192].reshape(64, 128), z[8192:16384].reshape(128, 64), z[16384:]


def decode(m, w, v, a):
    out = t.empty(64, 33, dtype=t.long)
    out[:, 0] = t.arange(64)
    proposed = slim = accepted = full = 0
    for row in out:
        i = 0
        while i < 32:
            n = min(4, 32 - i) if m != "full" else 1
            if m != "full":
                for j in range(i, i + n):
                    h = w[row[j], :16].tanh()
                    top, idx = (h @ v[:16]).topk(2)
                    proposed += 1
                    if m != "draft" and top[0] - top[1] < 0.5:
                        slim += 1
                        row[j + 1] = (
                            view(w[row[j], :64].tanh(), a, m) @ v[:64]
                        ).argmax()
                    else:
                        row[j + 1] = idx[0]
            truth = (w[row[i : i + n]].tanh() @ v).argmax(-1)
            full += n
            if m == "full":
                row[i + 1] = truth[0]
                i += 1
                continue
            for j in range(n):
                i += 1
                if row[i] != truth[j]:
                    row[i] = truth[j]
                    break
                accepted += 1
    return out, dict(
        proposed=proposed,
        slim=slim,
        accepted=accepted,
        full=full,
        mac=64 * (16 * proposed + 64 * slim + 128 * full),
    )


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(64, 128)
    v = t.randn(128, 64) / 8
    if kind == "aligned":
        v[64:] *= 0.25
    h = w.tanh()
    target = h @ v
    for m in ["full", "draft", "routed", "gain", "mirror"]:
        a = t.empty(0)
        train = 0.0
        if m in ["gain", "mirror"]:
            a = t.zeros(32, requires_grad=True)
            opt = t.optim.Adam([a], lr=0.03)
            start = time.perf_counter()
            for _ in range(100):
                opt.zero_grad()
                (view(h[:, :64], a, m) @ v[:64] - target).square().mean().backward()
                opt.step()
            train = time.perf_counter() - start
        with t.inference_mode():
            b = dump(m, w, v, a)
            args = load(b)
            assert all(t.equal(i, j) for i, j in zip(args[1:], (w, v, a)))
            y, stats = decode(*args)
            if m == "full":
                ref = y
            times = []
            for _ in range(5):
                start = time.perf_counter()
                z, _ = decode(*args)
                times.append(time.perf_counter() - start)
                assert t.equal(z, y)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                mismatch=int((y != ref).sum()),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=100 if a.numel() else 0,
                train_s=train,
                eval_s=statistics.median(times),
                tokens=2048,
                view_mults=stats["slim"] * dict(gain=64, mirror=128).get(m, 0),
                **stats,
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
