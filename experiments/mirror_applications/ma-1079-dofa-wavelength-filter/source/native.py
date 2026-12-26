"""Spatial-train and spatial-validation only. No test split imports into this phase."""
from time import perf_counter

import torch
from common import P, WORK, digest, dump, setup, wavelengths, write, RUNS
from model import (Trunk, Generator, features, load_trunk, pack, parity, resize, save_trunk,
                   split_native, teacher)
from spatial import panels, pixels, radiometry, standardize


@torch.inference_mode()
def build(target=WORK):
    start = perf_counter()
    model = teacher()
    ctx, proj = split_native(model.patch_embed)
    gen = pack(target / "native.st", "native", proj, ctx)
    native = Generator(target / gen["file"])
    # Independent 224-grid replica loaded from the entire native trunk for source parity.
    orig = Trunk(dict(dim=768, input_side=224, stride=16, depth=12, heads=12,
                      mlp_ratio=4, eps=1e-6)).eval()
    orig.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("patch_embed.")})
    nw = wavelengths("train")
    at224 = parity(model, orig, native, torch.randn(2, len(nw), 224, 224), nw)
    print("official at 224", at224, flush=True)
    del orig
    spatial = panels()
    raw = pixels(spatial["train"])
    stats = radiometry(raw)
    model = resize(model)
    tr = save_trunk(model, stats, spatial["train"].classes, target / "trunk.st")
    trunk, stats, _ = load_trunk(target / "trunk.st")
    info = dict(parity_224=at224, trunk=tr, generator=gen, splits={}, features={})
    for key in ("train", "val"):
        panel = spatial[key]
        bands = P["data"][key]
        if key == "val":
            raw = pixels(panel)
        x = standardize(raw, bands, stats)
        del raw
        nm = wavelengths(key)
        stats_parity = parity(model, trunk, native, x[:5], nm)
        print(key, "official parity", stats_parity, flush=True)
        info["splits"][key] = dict(**panel.facts(), parity=stats_parity)
        feat, wall = features(trunk, x, native(nm))
        info["features"][key] = dict(**dump(target / (key + ".st"),
                                           dict(x=feat, y=torch.from_numpy(panel.labels)), bands=bands),
                                     feature_wall_s=wall)
        del x
    info["wall_s"] = perf_counter() - start
    return info


if __name__ == "__main__":
    setup()
    if (RUNS / "AUDIT_OPENED.json").exists():
        raise RuntimeError("development closed")
    write(WORK / "native.json", build())
