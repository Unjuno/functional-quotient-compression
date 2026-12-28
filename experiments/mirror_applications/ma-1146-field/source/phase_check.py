"""Post hoc replace source phase with the first enrollment phase."""

from angular import *

a, x = load("jr1")
_, y = load("jr1", 3)
rows = []
for seed in [114601, 114602, 114603]:
    j, k = split(seed)
    phase = np.angle(np.fft.rfft(x[j[0]])).astype("f")
    s, _, _ = learn("view", seed, source(), a[j], x[j], phase)
    op, out, size, _, digest = codec("view", s)
    pred = decoder(op, out)(a[k])
    rows.append(
        dict(
            seed=seed,
            bytes=size,
            room_bytes=phase.nbytes + 16,
            sha256=digest,
            **metrics(pred, y[k]),
        )
    )
Path("runs/phase.json").write_text(json.dumps(rows, indent=2))
for k in ["lsd", "rt60", "phase", "room_bytes"]:
    print(k, mean(r[k] for r in rows))
