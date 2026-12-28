import numpy as np, json, sys, csv, hashlib
from pathlib import Path
from time import perf_counter as now

ranks = [0, 1, 2, 3, 4, 4, 3, 2]


def codec(m, p):
    h = json.dumps(
        dict(
            method=m,
            dtype=p[0].dtype.str,
            tasks=list(range(8)),
            shapes=[x.shape for x in p],
        )
    ).encode()
    assert len(h) <= 256
    blob = h.ljust(256) + b"".join(x.tobytes() for x in p)
    start = now()
    info = json.loads(blob[:256])
    v = np.frombuffer(blob[256:], dtype=info["dtype"])
    a, b = [
        x.reshape(s)
        for x, s in zip(np.split(v, [np.prod(info["shapes"][0])]), info["shapes"])
    ]
    assert np.array_equal(a, p[0]) and np.array_equal(b, p[1])
    return a @ b, len(blob), now() - start, hashlib.sha256(blob).hexdigest()


def candidates(l, r):
    d = l @ r
    u, s, v = np.linalg.svd(d, full_matrices=False)
    active = s > s.max() * 1e-8
    proj = (u * active[:, None, :]) @ u.transpose(0, 2, 1)
    yield "native", (l, r), proj, active.sum(1)
    yield "oracle", (u[:, :, :2] * s[:, None, :2], v[:, :2]), proj, active.sum(1)
    for m, x in [
        ("raw", l.mean(0)),
        ("joint", np.concatenate(d, axis=1)),
        ("consensus", proj.mean(0)),
    ]:
        q = np.linalg.svd(x, full_matrices=False)[0][:, :2]
        yield m, (q, q.T @ d), q @ q.T, active.sum(1)


def run(seed):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s)

    l = rand(8, 32, 4)
    l[:, :, :2] = rand(32, 2) + 0.05 * l[:, :, :2]
    l[:, :, 2:] *= 0.15
    r = rand(8, 4, 32)
    mask = np.arange(4) < np.array(ranks)[:, None]
    l *= mask[:, None]
    r *= mask[:, :, None]
    probes = rand(32, 64)
    rows = []
    for cond in [0, 1, 100, 10000, 1000000, 100000000]:
        for trial in range(3 if cond else 1):
            if cond:
                a, b = np.linalg.qr(rand(2, 8, 4, 4))[0]
                g = (a * np.geomspace(1, cond, 4)) @ b
                left, right = l @ g, np.linalg.solve(g, r)
            else:
                left, right = l, r
            for dtype in [np.float64, np.float32]:
                name = np.dtype(dtype).name
                if not cond:
                    if name == "float64":
                        refs = {}
                    refs[name] = {}
                start = now()
                methods = list(candidates(left.astype(dtype), right.astype(dtype)))
                build = now() - start
                for m, p, projector, rank in methods:
                    d, size, cold, h = codec(m, p)
                    if m == "native":
                        native = size
                    error = float(np.linalg.norm(d - l @ r) / np.linalg.norm(l @ r))
                    verdict = error <= 0.25 and size < native
                    x = probes.astype(dtype)
                    start = now()
                    for _ in range(10):
                        y = d @ x
                    wall = (now() - start) / 10
                    if not cond:
                        refs[name][m] = (projector, y, verdict, rank)
                    pr, yp, ok, rr = refs[name][m]
                    rows.append(
                        dict(
                            seed=seed,
                            condition=cond,
                            trial=trial,
                            dtype=name,
                            method=m,
                            rank_changes=int((rank != rr).sum()),
                            rank_wrong=int((rank != ranks).sum()),
                            projector=float(abs(projector - pr).max()),
                            output=float(abs(y - yp).max()),
                            error=error,
                            eligible=verdict,
                            changed=verdict != ok,
                            bytes=size,
                            all_build_s=build,
                            cold_s=cold,
                            warm_s=wall,
                            examples=64,
                            mac=8 * 32 * 32,
                            updates=0,
                            sha256=h,
                        )
                    )
    return rows


def decision(rows):
    if any(
        r["output"] or r["projector"] or r["changed"]
        for r in rows
        if not r["condition"]
    ):
        return "NOT ESTABLISHED"
    return (
        "FAIL"
        if any(
            r["rank_wrong"] or r["changed"] or max(r["output"], r["projector"]) > 1e-6
            for r in rows
            if r["dtype"] == "float64"
            and r["condition"] <= 1e6
            and r["method"] in ("native", "joint", "consensus")
        )
        else "PROMISING"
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
