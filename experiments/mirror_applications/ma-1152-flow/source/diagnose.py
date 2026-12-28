from flow import data, fit, dct, np, json

w, _ = fit([data(k, True) for k in ("L207", "D105", "E112")])
for k in ["L227", "Q301"]:
    a, b, _ = data(k)
    for seed in [115201, 115202, 115203]:
        c = np.random.default_rng(seed).permutation(len(a))[:4]
        d = dct((b[c] - a[c] @ w).mean(0), norm="ortho")
        print(
            json.dumps(
                dict(
                    room=k,
                    seed=seed,
                    first_four=d[:4].tolist(),
                    clipped=int((abs(d[:4]) > 31.75).sum()),
                    floor_fraction=float((b[c] < -99).mean()),
                )
            )
        )
