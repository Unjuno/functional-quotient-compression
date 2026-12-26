"""Use one sorted metadata record for reproducible safetensors hexdigests."""

import json
import os
from pathlib import Path
from time import perf_counter

import torch
from contract import (
    ALL,
    LOCK,
    LOG,
    OPEN,
    WORK,
    D,
    P,
    check,
    compact,
    digest,
    environment,
    setup,
    upstream,
    write,
)
from geography import weight
from safetensors import safe_open
from safetensors.torch import save_file


def store(path, tensors, **metadata):
    path = Path(path)
    tmp = path.with_suffix(".tmp-" + str(os.getpid()))
    payload = {k: v.detach().cpu().contiguous() for k, v in sorted(tensors.items())}
    save_file(payload, tmp, metadata={"contract": compact(metadata)})
    tmp.replace(path)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def load(row, dest=WORK):
    p = check(dest / row["file"], row["sha256"], row["bytes"])
    with safe_open(p, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["contract"])
        return {k: f.get_tensor(k) for k in list(f.keys())}, meta


def create(full):
    upstream()
    from hubconf import AnySat

    args = {} if full else {"modalities.all": ALL, "spatial_encoder.modalities.all": ALL}
    return AnySat(model_size="base", flash_attn=False, **args).eval()


def contract():
    return {
        "version": 1,
        "architecture": "AnySat_base",
        "implementation": P["upstream"]["commit"],
        "modalities": ALL,
        "sensors": D["sensors"],
        "patch_m": D["patch_m"],
        "side": D["side"],
        "dense_channels": 1536,
        "output": "dense",
        "classes": D["names"],
        "cereal": D["cereal"],
        "class_ids": {"0": 0, "1": 1, "3": 3, "19": -1},
        "other_crops": 4,
        "preprocessing": "center crop to 240 m, FP32 block means, nearest expansion and population std per channel on stack, floor 1e-6",
        "time_policy": "argmin distance to day, first tie",
        "dates": D["dates"],
        "day0": 20180901,
        "temporal": "S1A and S2 stored order, SPOT single RGB",
        "ratio_unit": "integer multiple of delivered product pixel size",
        "supported_ratios": [1, 2, 3, 4],
        "dtype": "float32",
        "flash_attn": False,
    }


def released():
    path = weight()
    net = create(True)
    raw = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["state_dict"]
    net.model.load_state_dict(raw, strict=True)
    assert len(net.model.blocks) == 7 and len(net.model.spatial_encoder.predictor_blocks) == 6
    return net


def save_backbone(full, dest=WORK):
    states = full.model.state_dict()
    keep = {}
    sizes = {}
    for name, tensor in states.items():
        part = name.split(".")[0]
        sizes[part] = sizes.get(part, 0) + tensor.numel() * tensor.element_size()
        if not part.startswith("projector_") or part.removeprefix("projector_") in ALL:
            keep[name] = tensor
    assert len([k for k in sizes if k.startswith("projector_")]) == 11
    assert sum(sizes.values()) == 125905447 * 4
    assert all(v.dtype == torch.float32 for v in keep.values())
    info = contract()
    bundle = store(dest / "anysat3.st", keep, **info)
    full_bundle = store(
        dest / "anysat11.st", states, **{**info, "modalities": full.config["modalities"]["all"]}
    )
    ablation = {}
    for s in ALL:
        prefix = "projector_" + s + "."
        stripped = {k: v for k, v in keep.items() if not k.startswith(prefix)}
        item = store(
            dest / ("without-" + s + ".st"),
            stripped,
            **{**info, "modalities": [k for k in ALL if k != s]},
        )
        # File differences include the shortened modality list and the serialized tensor directory.
        ablation[s] = {"without": item, "bytes_removed": bundle["bytes"] - item["bytes"]}
        (dest / item["file"]).unlink()
    # The unabridged reserialization can always be recreated from the pinned checkpoint.
    (dest / full_bundle["file"]).unlink()
    return {
        "reduced": bundle,
        "full_state_serialized": full_bundle,
        "tensor_bytes_before_header": sizes,
        "removed_diagnostic": ablation,
        "release_archive_bytes": weight().stat().st_size,
    }


def restore(row, dest=WORK):
    state, meta = load(row, dest)
    assert meta == contract()
    model = create(False)
    model.model.load_state_dict(state, strict=True)
    return model


def forward(model, s, x, dates=None):
    inp = {s: x}
    if s != "spot":
        assert dates.shape == x.shape[:2]
        inp[s + "_dates"] = dates
    out = model(inp, patch_size=D["patch_m"], output="dense", output_modality=s)
    return out.contiguous()


def parity(full, reduced, s, x, dates):
    a = forward(full, s, x, dates)
    b = forward(reduced, s, x, dates)
    assert a.shape == b.shape == (len(x), 24, 24, 1536)
    assert torch.isfinite(a).all() and torch.equal(a, b)
    return float((a - b).abs().max())


@torch.inference_mode()
def prepare():
    if OPEN.exists() or LOCK.exists():
        raise RuntimeError("frozen")
    t = perf_counter()
    full = released()
    report = save_backbone(full)
    net = restore(report["reduced"])
    rnd = torch.Generator().manual_seed(108100)
    errors = {}
    for s in ALL:
        shape = (2, 3, 240, 240) if s == "spot" else (2, 4, D["sensors"][s]["channels"], 24, 24)
        x = torch.randn(shape, generator=rnd)
        dates = None if s == "spot" else torch.tensor([[166, 226, 286, 346]] * len(x))
        errors[s] = parity(full, net, s, x, dates)
        print("parity", s, errors[s], flush=True)
    report.update(synthetic_parity=errors, environment=environment(), wall_s=perf_counter() - t)
    write(LOG / "BACKBONE.json", report)
    print(report["reduced"], report["full_state_serialized"], flush=True)


if __name__ == "__main__":
    setup()
    prepare()
