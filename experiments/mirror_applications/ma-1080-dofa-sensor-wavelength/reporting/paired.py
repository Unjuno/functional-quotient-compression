"""Post-lock descriptive test. No parameters or fresh choices."""

from pathlib import Path
from time import perf_counter
import csv
import io

import torch
from torch.nn import functional as F

from settings import RUN, DEST, HERE, SENSORS, check, get, write, digest, require_audit, setup
from scenes import panel, normalize
from spectral import tokens, generators, load_trunk
from features80 import loaded
from readout import logits

SPEC = HERE / "reporting" / "DIAGNOSTIC.json"


def roll_in_scene(scene):
    ix = torch.empty_like(scene)
    for i in torch.unique(scene):
        group = torch.nonzero(scene == i).flatten()
        ix[group] = group.roll(1)
    assert (ix != torch.arange(len(ix))).all() and (scene[ix] == scene).all()
    return ix


def similarity(a, b, roll):
    assert a.shape == b.shape
    a, b = a.double(), b.double()
    scale = ((a.square().sum() + b.square().sum()) / 2).sqrt()
    c = F.cosine_similarity(a, b, dim=-1).mean()
    d = F.cosine_similarity(a, b[roll], dim=-1).mean()
    return {
        "matched": float(c),
        "shifted": float(d),
        "excess": float(c - d),
        "symmetric_error": float((a - b).norm() / scale),
    }


def diagnostic(x, kernel, vec):
    w, b = kernel
    return {
        "blue": tokens(x[:, :1], w[:1], None),
        "nir": tokens(x[:, 2:], w[2:], None),
        "patch": tokens(x, w, b),
        "token": vec,
    }


def agreement(dev, x, tag, roll, weights):
    values = []
    for s, r in dev["heads"][tag].items():
        h = loaded(DEST, r)
        a, b = [logits(x[k], h, k).argmax(-1) for k in SENSORS]
        # Matched pixels use the same footprint label coverage. A second comparison
        # on unweighted tokens uses exactly the same rule for each geographic null.
        same = a == b
        values.append(
            torch.stack(
                [
                    (same * weights).sum() / weights.sum(),
                    same.double().mean(),
                    (a == b[roll]).double().mean(),
                ]
            )
        )
    return torch.stack(values).mean(0).tolist()


@torch.inference_mode()
def run():
    start = perf_counter()
    require_audit()
    dev = get(RUN / "DEVELOPMENT.json")
    m = dev["models"]
    gens = generators(m, DEST)
    _, stats, _ = load_trunk(check(DEST / "trunk.st", m["trunk"]["sha256"]))
    rows = []
    for ctx in ["fit", "test"]:
        trace = get(RUN / ("AUDIT_" + ctx.upper() + ".json"))
        raw, y, scene, facts = panel("audit", ctx)
        assert trace["facts"] == facts
        roll = roll_in_scene(scene)
        z = normalize(raw, stats, ctx)
        for method in get(SPEC)["comparisons"]:
            vec = {k: loaded(DEST, trace["features"][k][method])["x"] for k in SENSORS}
            pair = [diagnostic(z[k], gens[method](k, ctx), vec[k]) for k in SENSORS]
            u, v, w = agreement(dev, vec, method, roll, y.sum(-1).double())
            for key in pair[0]:
                stats_row = similarity(pair[0][key], pair[1][key], roll)
                rows.append(
                    {
                        "context": ctx,
                        "method": method,
                        "stage": key,
                        **stats_row,
                        "pixel_agreement": u if key == "token" else "",
                        "token_agreement": v if key == "token" else "",
                        "shifted_token_agreement": w if key == "token" else "",
                    }
                )
    assert len(rows) == 56
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    file = HERE / "PAIRED.csv"
    file.write_text(buf.getvalue())
    write(
        HERE / "reporting" / "DIAGNOSTIC_CHECK.json",
        {
            "experiment_id": "MA-1080",
            "stage": "descriptive",
            "sha256": digest(file),
            "rows": len(rows),
            "spec_sha256": digest(SPEC),
            "code_sha256": digest(Path(__file__)),
            "wall_s": perf_counter() - start,
            "checked_cache_hashes": True,
            "no_fixed_points_within_scene": True,
            "timing_included_in_primary": False,
        },
    )
    print(len(rows), digest(file), flush=True)


if __name__ == "__main__":
    setup()
    run()
