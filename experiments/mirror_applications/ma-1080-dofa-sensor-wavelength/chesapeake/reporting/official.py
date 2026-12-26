"""Double-check the unexpected crossed-panel effect against the official model on each scene."""

import json
import sys
from hashlib import sha256

import torch
from features80 import loaded
from model import teacher, tokens
from physical import models, panel
from scenes import normalize
from spectral import make_trunk, nm_for
from study import HOME, LOG, SENSORS, WORK, get, require_audit, setup


def magnitude(value):
    return float(value.double().square().mean().sqrt())


def difference(a, b):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=3e-5)
    return float((a - b).abs().max())


@torch.inference_mode()
def check():
    require_audit()
    trunk, stats, generators = models(get(LOG / "FIT.json")["trunk"])
    official = teacher()
    make_trunk(official, 128)
    result = {}
    for c in ["fit", "test"]:
        ev = get(LOG / ("AUDIT_" + c.upper() + ".json"))
        raw, _, groups, facts = panel("audit", c)
        assert facts == ev["facts"]
        inputs = normalize(raw, stats, c)
        index = torch.tensor([torch.where(groups == i)[0][0] for i in range(8)])
        assert groups[index].tolist() == list(range(8))
        for s in SENSORS:
            z = inputs[s][index]
            nm = nm_for(s, c)
            w, b = generators["native"](s, c)
            ref = loaded(WORK, ev["features"][s]["native"])["x"][index]
            trace = {}

            def last(_module, _args, value, trace=trace):
                trace["feature"] = value

            def first(_module, _args, value, trace=trace):
                trace["patch"] = value[0]

            handles = [
                official.blocks[-1].register_forward_hook(last),
                official.patch_embed.register_forward_hook(first),
            ]
            try:
                y = official.forward_features(z, [v / 1000 for v in nm])
            finally:
                for handle in handles:
                    handle.remove()
            loc = official.fc_norm(trace["feature"][:, 1:])
            output = {
                "nm": nm,
                "patch_max": difference(tokens(z, w, b), trace["patch"]),
                "pooled_max": difference(trunk(z, w, b), y),
                "readout_feature_max": difference(loc, ref),
                "index_hash": sha256(index.numpy().tobytes()).hexdigest(),
            }
            if c == "test":
                a, d = generators["native"](s, "fit")
                delta = tokens(z, w, b) - tokens(z, a, d)
                parts = [tokens(z[:, i : i + 1], (w - a)[i : i + 1], None) for i in range(3)]
                parts.append((b - d).expand_as(delta))
                assert magnitude(sum(parts) - delta) <= 1e-5 * magnitude(delta)
                output["patch_difference_rms"] = magnitude(delta)
                output["terms"] = {
                    k: {
                        "rms": magnitude(v),
                        "projected_fraction": float(
                            (v.double() * delta).sum() / delta.double().square().sum()
                        ),
                    }
                    for k, v in zip(["blue", "middle", "nir", "bias"], parts, strict=True)
                }
            result[c + "-" + s] = output
            print(
                c,
                s,
                output["patch_max"],
                output["pooled_max"],
                output["readout_feature_max"],
                flush=True,
            )
    out = HOME / "reporting/OFFICIAL.json"
    text = json.dumps(result, indent=2) + "\n"
    if "--check" in sys.argv:
        assert out.read_text() == text
    else:
        out.write_text(text)


if __name__ == "__main__":
    setup()
    check()
