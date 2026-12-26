"""Run a single paid generator and trunk at a time. Store full precision features off Git."""

from time import perf_counter
import torch
from settings import DEST, LOCK, MARK, NAMES, SENSORS, check, dump, read, setup, write
from scenes import normalize, panel, radiometry
from spectral import build, encode, generators, load_trunk, tokens


def feature_key(tag):
    return "native" if tag in ("compiled", "independent") else tag


def head_key(tag):
    return {"compiled": "native", "reverse": "mirror"}.get(tag, tag)


def keys(split):
    return [k for k in NAMES if feature_key(k) == k and not (k == "reverse" and split == "train")]


def compute(trunk, x, kernel):
    return torch.cat([encode(trunk, b, kernel) for b in x.split(12)])


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1.0e-18))


@torch.inference_mode()
def extract(payload, split, context, dest=DEST, inputs=None):
    start = perf_counter()
    raw, y, ix, facts = panel(split, context) if inputs is None else inputs
    trunk, stats, _ = load_trunk(check(dest / payload["trunk"]["file"], payload["trunk"]["sha256"]))
    gens = generators(payload, dest)
    x = normalize(raw, stats, context)
    name = split + "-" + context
    labels = dump(dest / (name + "-counts.st"), dict(y=y, scene=ix), scenes=facts["scenes"])
    results = {}
    for sensor, data in x.items():
        by_method = {}
        native = gens["native"](sensor, context)
        if context == "test":
            exact = gens["compiled"](sensor, context)
            assert all(torch.equal(a, b) for a, b in zip(native, exact))
        ref = tokens(data, *native)
        ref_feat = None
        for k in keys(split):
            wall = perf_counter()
            kernel = gens[k](sensor, context)
            z = compute(trunk, data, kernel)
            elapsed = perf_counter() - wall
            assert z.shape == (len(data), 64, 768) and torch.isfinite(z).all()
            if k == "native":
                ref_feat = z
            ds = dict(
                kernel=rel(kernel[0], native[0]),
                patch=rel(tokens(data, *kernel), ref),
                feature=rel(z, ref_feat),
            )
            by_method[k] = dict(
                **dump(
                    dest / (name + "-" + sensor + "-" + k + ".st"),
                    dict(x=z),
                    context=context,
                    sensor=sensor,
                    method=k,
                    split=split,
                ),
                seconds=elapsed,
                images=len(data),
                rel_error=ds,
            )
            print(name, sensor, k, f"{elapsed:.2f}s", flush=True)
        results[sensor] = by_method
    return dict(counts=labels, facts=facts, features=results, wall_s=perf_counter() - start)


def loaded(dest, row):
    path = check(dest / row["file"], row["sha256"])
    assert path.stat().st_size == row["bytes"]
    return read(path)[0]


def inputs(dest, pack, method):
    return {
        sensor: loaded(dest, pack["features"][sensor][feature_key(method)])["x"] for sensor in SENSORS
    }


@torch.inference_mode()
def prepare(dest=DEST):
    if LOCK.exists() or MARK.exists():
        raise RuntimeError("development closed")
    first = panel("train")
    stats = radiometry(first[0])
    payload = build(normalize(first[0], stats, "fit"), stats, dest)
    write(dest / "build.json", payload)
    panels = {
        "train": extract(payload, "train", "fit", dest, first),
        "dev": extract(payload, "dev", "fit", dest),
    }
    write(
        dest / "preparation.json",
        dict(models=payload, panels=panels, stats=stats.tolist(), audit_opened=False),
    )


if __name__ == "__main__":
    setup()
    prepare()
