import numpy as np, json
from bind import inverse, eye

for s in [183011, 183012, 183013]:
    a = inverse("correlation", s + 1000000)(eye).transpose(0, 2, 1).astype("d")
    k = a[:, :16].reshape(64, 64)
    noise = a[:, 16:].reshape(192, 64) @ np.linalg.pinv(k, rcond=1e-6)
    print(
        s,
        "condition",
        np.linalg.cond(k),
        "expected filler NMSE",
        (192 + (noise**2).sum()) / 256,
        "observed",
        next(
            r["unbinding_nmse"]
            for r in json.load(open("runs/fresh.json"))
            if r["seed"] == s
            and r["kind"] == "private"
            and r["mode"] == "jointcorrelation"
        ),
    )
