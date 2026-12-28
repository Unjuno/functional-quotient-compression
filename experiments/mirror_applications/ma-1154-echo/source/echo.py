import csv, json, hashlib, time, sys
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read

MODES = "raw standalone mirror late retrieval".split()


def shift(x, n):
    a = np.roll(x, n)
    if n > 0:
        a[:n] = 0
    if n < 0:
        a[n:] = 0
    return a


def peak(x):
    return int(abs(x).argmax())


def rt(x):
    d = np.cumsum(x[:, ::-1] ** 2, 1)
    return (
        3
        * ((d > d[:, -1:] * 10**-2.5).sum(1) - (d > d[:, -1:] * 10**-0.5).sum(1))
        / 16000
    )


def encode(m, k, c, y):
    head = bytes([1, MODES.index(m)]) + k.to_bytes(2, "little")
    if m == "raw":
        return head + y.astype("<f4").tobytes()
    if m == "standalone":
        bank = []
    elif m == "retrieval":
        bank = c
    else:
        t = int(np.median(list(map(peak, c))))
        bank = [np.mean([shift(x, t - peak(x)) for x in c], 0)]
    parts = [head, np.array(bank, "<f4").tobytes()]
    for x in y:
        e = x
        if len(bank):
            s = np.stack([shift(a, peak(x) - peak(a)) for a in bank])
            g = (s @ x) / (s * s).sum(1)
            r = x - g[:, None] * s
            j = int(np.linalg.norm(r, axis=1).argmin())
            if m == "retrieval":
                parts.append(bytes([j]))
            parts.extend(
                [peak(x).to_bytes(2, "little"), np.array(g[j], "<f4").tobytes()]
            )
            e = r[j]
            if m == "late":
                e = e.copy()
                e[: peak(x) + 801] = 0
        idx = np.argsort(-abs(e))[:k]
        parts.extend([idx.astype("<u2").tobytes(), e[idx].astype("<f4").tobytes()])
    return b"".join(parts)


def restore(p):
    m = MODES[p[1]]
    k = int.from_bytes(p[2:4], "little")
    if m == "raw":
        return np.frombuffer(p, "<f4", offset=4).reshape(20, -1)
    n = dict(standalone=0, retrieval=4).get(m, 1)
    bank = np.frombuffer(p, "<f4", n * 16000, 4).reshape(n, 16000)
    o = 4 + n * 64000
    y = np.zeros((20, 16000))
    for x in y:
        if n:
            j = 0
            if n == 4:
                j = p[o]
                o += 1
            t = int.from_bytes(p[o : o + 2], "little")
            x[:] = (
                shift(bank[j], t - peak(bank[j])) * np.frombuffer(p, "<f4", 1, o + 2)[0]
            )
            o += 6
        x[np.frombuffer(p, "<u2", k, o)] += np.frombuffer(p, "<f4", k, o + 2 * k)
        o += 6 * k
    assert o == len(p)
    return y


def run(stage):
    dev = stage == "development"
    rows = []
    inputs = {}
    for i, name in enumerate(
        ["VUT_FIT_L207"]
        if dev
        else ["Hotel_SkalskyDvur_ConferenceRoom2", "VUT_FIT_Q301", "VUT_FIT_L227"]
    ):
        seed = 1154 if dev else 115401 + i
        files = sorted((Path("data") / name).rglob("rir.wav"))[:24]
        assert len(files) == 24
        inputs[name] = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        }
        a = np.stack([read(p)[1] for p in files]).astype(float)
        assert a.shape == (24, 16000)
        a = a[np.random.default_rng(seed).permutation(24)]
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        c, y = a[:4], a[4:]
        for k in (0, 64, 512, 2048):
            for m in MODES:
                if m == "raw" and k or m == "late" and not k:
                    continue
                taps = k + (534 if m == "standalone" else 0)
                t = time.perf_counter()
                p = encode(m, taps, c, y)
                enc = time.perf_counter() - t
                z = restore(p)
                np.testing.assert_array_equal(z, restore(bytes(bytearray(p))))
                t = time.perf_counter()
                for _ in range(10):
                    restore(p)
                us = (time.perf_counter() - t) * 1e6 / 200
                rows.append(
                    dict(
                        room=name,
                        seed=seed,
                        mode=m,
                        budget=k,
                        taps=taps,
                        bytes=len(p),
                        private_B=(
                            len(p)
                            - 4
                            - 64000 * dict(raw=0, standalone=0, retrieval=4).get(m, 1)
                        )
                        // 20,
                        context=4,
                        encoded=20,
                        updates=0,
                        scale_ops=16000 if m in ("mirror", "late", "retrieval") else 0,
                        encode_s=enc,
                        decode_us=us,
                        nmse=np.sum((z - y) ** 2, 1).mean(),
                        rt60=np.mean(abs(rt(z) - rt(y))),
                        target_rt=rt(y).mean(),
                        sha256=hashlib.sha256(p).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(inputs=inputs, rows=rows), indent=2)
    )
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for k in (0, 64, 512, 2048):
        for m in MODES:
            a = [
                [r[j] for j in ("bytes", "decode_us", "nmse", "rt60")]
                for r in rows
                if r["mode"] == m and r["budget"] == k
            ]
            if a:
                print(k, m, np.mean(a, 0))


if __name__ == "__main__":
    run(sys.argv[1])
