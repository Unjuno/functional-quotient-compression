from neutral import (
    np,
    world,
    pre,
    probe,
    codec,
    soft,
    now,
    Path,
    sys,
    csv,
    json,
    forward,
    prepare,
)
import hashlib


def build_bank(model, ids, m):
    a = dict(
        ids=ids,
        method=np.array(m, dtype="S16"),
        mapping=np.arange(4, dtype=np.uint8)
        if m in ("copy", "native")
        else np.zeros(4, dtype=np.uint8),
    )
    if m == "refill":
        return a
    if m == "native":
        for i in range(4):
            a[str(i)] = pre(model, ids, i)[0]
    elif m == "late":
        a["0"] = pre(model, ids)[0]
    else:
        a["0"] = prepare(model, ids, "replay")["shared"]
        if m != "replay":
            for i in range(4):
                a["p" + str(i)] = pre(model, ids, i)[0][1:].copy()
                if m == "copy" and i:
                    a[str(i)] = a["0"].copy()
    return a


def fork(a):
    return [a[str(k)] for k in a["mapping"]] if "0" in a else []


def invoke(model, a, handles, i, tok):
    m = a["method"].item().decode()
    if m == "replay":
        return probe(model, dict(ids=a["ids"], shared=handles[i]), m, i, tok)
    if m in ("copy", "alias"):
        return forward(
            model,
            dict(
                shared=handles[i],
                private=np.broadcast_to(a["p" + str(i)], (4, 1, 2, len(a["ids"]), 32)),
            ),
            "hybrid",
            i,
            tok,
        )
    kv = pre(model, a["ids"], i)[0] if m == "refill" else handles[i]
    return forward(
        model, dict(private=np.broadcast_to(kv, (4, *kv.shape))), "native", i, tok
    )


def run(seed):
    model, _, _ = world(seed)
    model, size, mh = codec(model)
    rng = np.random.default_rng(seed + 1000000)
    rows = []
    for n in (128, 512):
        raw = rng.integers(32, size=n, dtype=np.uint8).tobytes()
        requests = rng.integers(32, size=(32, 2))
        for m in ["native", "refill", "alias", "copy", "replay", "late"]:
            start = now()
            ids = np.frombuffer(raw, dtype=np.uint8)
            assert ids.max() < 32
            parse = now() - start
            start = now()
            a = build_bank(model, ids, m)
            build = now() - start
            a, cost, h = codec(a)
            start = now()
            handles = fork(a)
            fork_s = now() - start
            count = len({x.ctypes.data for x in handles})
            assert count == dict(copy=4, native=4, refill=0).get(m, 1)
            unique = {x.ctypes.data: x.nbytes for x in list(a.values()) + handles}
            start = now()
            first = invoke(model, a, handles, 0, requests[0, 0])
            cold = now() - start
            out = []
            times = []
            for j, (tok, _) in enumerate(requests):
                start = now()
                y = invoke(model, a, handles, j % 4, tok)
                times.append(now() - start)
                out.append(y)
            assert np.array_equal(first, out[0])
            logits = np.stack(out)
            if m == "native":
                ref = logits
            extra = {
                "refill": 2 * n * (4096 + 64 * n + 256),
                "replay": n * (4096 + 64 * n + 256),
            }.get(m, 0)
            rows.append(
                dict(
                    seed=seed,
                    length=n,
                    method=m,
                    bytes=size + cost,
                    cache=cost,
                    resident=sum(unique.values()),
                    prefix_buffers=count,
                    forks=len(handles),
                    duplicate_bytes=3 * n * 512 if m == "copy" else 0,
                    error=np.max(abs(logits - ref)),
                    nll=-np.log(soft(logits)[np.arange(32), requests[:, 1]]).mean(),
                    parse_s=parse,
                    build_s=build,
                    fork_s=fork_s,
                    first_s=cold,
                    p95_us=np.percentile(times, 95) * 1e6,
                    wall_s=sum(times),
                    mac=2 * (4096 + 64 * (n + 1) + 256) + 1024 + extra,
                    updates=0,
                    examples=32,
                    model_hash=mh,
                    cache_hash=h,
                    token_hash=hashlib.sha256(raw).hexdigest(),
                    times=json.dumps(times),
                )
            )
    return rows


def decision(rows):
    return "NOT ESTABLISHED"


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
