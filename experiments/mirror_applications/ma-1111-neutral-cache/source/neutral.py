from cache import (
    np,
    world,
    soft,
    adapt,
    S,
    pre,
    build,
    codec,
    now,
    Path,
    json,
    csv,
    sys,
    forward,
)


def replay(model, state, i):
    x = model["embed"][state["ids"]]
    q, _, _, o = model["w"][0]
    k, v = state["shared"][0]
    a, b, c, d = model["f"][i, 0]
    logits = adapt(x @ q, b, a) @ k.T / S
    logits[np.triu_indices(len(x), 1)] = -np.inf
    return x + adapt(soft(logits) @ v, c, d) @ o


def prepare(model, ids, m):
    if m in ("native", "hybrid"):
        return build(model, ids, m)
    k, v = model["w"][0, 1:3]
    x = model["embed"][ids]
    state = dict(
        ids=ids, method=np.array(m, dtype="S16"), shared=np.stack([x @ k, x @ v])[None]
    )
    if m == "replay":
        return state
    base = pre(model, ids)[1][1].copy()
    state["base"] = base
    if m == "r0":
        return state
    diff = np.stack([replay(model, state, i) - base for i in range(4)])
    if m == "full":
        state["diff"] = diff
    else:
        u, s, v = np.linalg.svd(diff, full_matrices=False)
        r = int(m[1:])
        state.update(left=u[:, :, :r] * s[:, None, :r], right=v[:, :r].copy())
    return state


def probe(model, state, m, i, token):
    if m in ("native", "hybrid"):
        return forward(model, state, m, i, token)
    if m == "replay":
        h = replay(model, state, i)
    elif m == "full":
        h = state["base"] + state["diff"][i]
    elif m == "r0":
        h = state["base"]
    else:
        h = state["base"] + state["left"][i] @ state["right"][i]
    k, v = model["w"][1, 1:3]
    local = dict(shared=(state["shared"][0], (h @ k, h @ v)))
    return forward(model, local, "view", i, token)


def run(seed):
    model, ids, probes = world(seed)
    model, size, mh = codec(model)
    rows = []
    for m in [
        "native",
        "hybrid",
        "full",
        "replay",
        "r0",
        "r2",
        "r4",
        "r8",
        "r16",
        "r32",
    ]:
        start = now()
        a = prepare(model, ids, m)
        build_s = now() - start
        state, cost, h = codec(a)
        if m != "native":
            assert state["shared"].shape == (1, 2, 128, 32)
        start = now()
        first = probe(model, state, m, 0, probes[0, 0])
        cold = now() - start
        times = []
        out = []
        for j, (token, _) in enumerate(probes):
            start = now()
            y = probe(model, state, m, j % 4, token)
            times.append(now() - start)
            out.append(y)
        assert np.array_equal(first, out[0])
        logits = np.stack(out)
        if m == "native":
            ref = logits
        extra = 0 if m in ("native", "hybrid") else 128 * 32 * 64
        if m == "replay":
            extra += 128 * (2 * 1024 + 2 * 128 * 32 + 256)
        if m.startswith("r") and m != "replay":
            extra += 128 * 32 * int(m[1:])
        rows.append(
            dict(
                seed=seed,
                method=m,
                error=np.max(abs(logits - ref)),
                nll=-np.log(soft(logits)[np.arange(64), probes[:, 1]]).mean(),
                bytes=size + cost,
                cache=cost,
                model=size,
                build_s=build_s,
                first_s=cold,
                p95_us=np.percentile(times, 95) * 1e6,
                wall_s=sum(times),
                examples=64,
                updates=0,
                mac=2 * (4 * 1024 + 129 * 64 + 256) + 1024 + extra,
                model_hash=mh,
                cache_hash=h,
                times=json.dumps(times),
            )
        )
    return rows


def decision(rows):
    def val(m, k):
        return [r[k] for r in rows if r["method"] == m]

    if (
        max(
            r["error"]
            for r in rows
            if r["method"] in ["full", "replay", "r32", "hybrid"]
        )
        > 1e-9
    ):
        return "NOT ESTABLISHED"
    return (
        "PROMISING"
        if max(val("r4", "error")) <= 0.01
        and np.mean(val("r4", "p95_us"))
        < min(np.mean(val(m, "p95_us")) for m in ("full", "replay"))
        and max(val("r4", "bytes")) < min(val("full", "bytes"))
        else "FAIL"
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
