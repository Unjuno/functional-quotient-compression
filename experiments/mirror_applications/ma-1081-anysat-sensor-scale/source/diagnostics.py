"""Descriptive decomposition specified in DIAGNOSTICS.md. No fitted quantities change."""

import argparse
import csv
from collections import defaultdict
from statistics import mean

import torch
import torch.nn.functional as F
from bundle import load
from contract import HOME, LOG, SEEDS, read, setup, sha, write
from encode import cached, cells
from evaluation import as_csv, panel
from independent import confusions, detail, summarize
from reproduce import ensure_sealed_history
from sampling import truth

METHODS = ("spatial", "view")
VARIANTS = ("neither", "patch", "subpatch", "both")


def boundary():
    a = torch.arange(24) // 4
    lo = (torch.arange(24) - 1).clamp_min(0) // 4
    hi = (torch.arange(24) + 1).clamp_max(23) // 4
    edge = (a != lo) | (a != hi)
    mask = edge[:, None] | edge[None, :]
    assert int(mask.sum()) == 380
    return mask


def responses(tensors, x, dx, s, r, k):
    assert k in METHODS
    a = tensors["gain"][int(s != "s1")]
    w = tensors["weight"][0]
    b = tensors["bias"][0]
    factor = 1.0 if k == "spatial" else (r - 1) / 2
    gain = a * factor
    y = F.linear(x, w, b)
    term = gain * dx
    results = {"neither": y}
    for name, idx in [("patch", slice(0, 768)), ("subpatch", slice(768, None))]:
        t = x.clone()
        t[..., idx] += term[..., idx]
        results[name] = F.linear(t, w, b)
    results["both"] = F.linear(x + term, w, b)
    folded = y + factor * F.linear(dx, w * a.unsqueeze(0))
    return results, folded


def updated(y, baseline, current):
    mask = y >= 0
    n = mask.sum()
    flips = (baseline != current) & mask
    prev = (y == baseline) & mask
    after = (y == current) & mask
    gained = (after & ~prev).sum()
    lost = (prev & ~after).sum()
    return {
        "valid": int(n),
        "changed": int(flips.sum()),
        "corrected": int(gained),
        "damaged": int(lost),
        "net_correct": int(gained - lost),
    }


@torch.inference_mode()
def analyze():
    ensure_sealed_history()
    with (HOME / "RESULTS_CORE.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {(p["sensor"], int(p["ratio"]), int(p["seed"]), p["method"]): p for p in rows}
    edge = boundary()
    labels, geo = truth("test")
    valid = labels >= 0
    groups = read(LOG / "DATA_TEST.json")["facts"]["areas"]
    y = labels.numpy()
    fits = read(LOG / "FIT.json")["final"]
    states = {
        (seed, k): load(fits[str(seed)]["artifacts"][k])[0] for seed in SEEDS for k in METHODS
    }
    values = []
    comparisons = []
    for s, r in cells("test"):
        features = cached("test", s, r)
        repeated = features[:, ::4, ::4, :768].repeat_interleave(4, 1).repeat_interleave(4, 2)
        assert torch.equal(repeated, features[..., :768])
        del repeated
        dx = [detail(x) for x in features.split(4)]
        interior_max = max(float(t[..., :768][:, ~edge].abs().max()) for t in dx)
        for seed in SEEDS:
            for k in METHODS:
                meta = {"sensor": s, "ratio": r, "group": panel(s, r), "seed": seed, "method": k}
                pred = defaultdict(list)
                max_error, sse, ssz, flips = 0.0, 0.0, 0.0, 0
                for x, contrast in zip(features.split(4), dx, strict=True):
                    z, folded = responses(states[seed, k], x, contrast, s, r, k)
                    for variant, logits in z.items():
                        assert torch.isfinite(logits).all()
                        pred[variant].append(logits.argmax(-1))
                    orig = z["both"]
                    diff = folded - orig
                    max_error = max(max_error, float(diff.abs().max()))
                    sse += float(diff.double().square().sum())
                    ssz += float(orig.double().square().sum())
                    flips += int((orig.argmax(-1) != folded.argmax(-1)).sum())
                maps = {t: torch.cat(v).to(torch.uint8).numpy() for t, v in pred.items()}
                base = maps["neither"]
                scores = {}
                for name in VARIANTS:
                    result = maps[name]
                    digest = sha(result.tobytes())
                    cm = confusions(y, result)
                    m, f, iou = summarize(cm.sum(0))
                    scores[name] = float(m)
                    if name == "both" or (k == "view" and name == "neither"):
                        rec = expected[s, r, seed, k if name == "both" else "zero"]
                        assert (
                            digest == rec["prediction_sha256"]
                            and abs(float(rec["miou"]) - m) < 1e-12
                        )
                    transitions = updated(y, base, result)
                    splits = {}
                    for desc, condition in [("boundary", edge), ("inside", ~edge)]:
                        mask = (valid & condition).numpy()
                        entry = updated(y[mask], base[mask], result[mask])
                        splits.update({desc + "_" + key: value for key, value in entry.items()})
                    for a, b in transitions.items():
                        assert b == splits["inside_" + a] + splits["boundary_" + a]
                    values.append(
                        {
                            **meta,
                            "active": name,
                            "miou": float(m),
                            "macro_f1": float(f),
                            **{f"iou_{i}": float(t) for i, t in enumerate(iou)},
                            **{
                                t: float(summarize(cm[geo.numpy() == j].sum(0))[0])
                                for j, t in enumerate(groups)
                            },
                            **transitions,
                            **splits,
                            "prediction_sha256": digest,
                        }
                    )
                comparisons.append(
                    {
                        **meta,
                        "max_abs_logit": max_error,
                        "relative_rms": (sse / ssz) ** 0.5,
                        "fp32_argmax_differences": flips,
                        "logit_vectors": int(labels.numel()),
                        "interior_patch_max_contrast": interior_max,
                        "miou_interaction": scores["both"]
                        - scores["patch"]
                        - scores["subpatch"]
                        + scores["neither"],
                    }
                )
        del features, dx
        print("decomposed", s, r, flush=True)
    assert len(comparisons) == 72 and len(values) == 288
    result = {}
    for group in ("KNOWN", "GSD", "SENSOR", "BOTH"):
        result[group] = {}
        for k in METHODS:
            score = {}
            for name in VARIANTS:
                chosen = [
                    row
                    for row in values
                    if row["method"] == k and row["group"] == group and row["active"] == name
                ]
                score[name] = {
                    q: mean(row[q] for row in chosen) for q in ("miou", "macro_f1", *groups)
                }
                for p in ["", "inside_", "boundary_"]:
                    n = sum(row[p + "valid"] for row in chosen)
                    for q in ["changed", "net_correct"]:
                        score[name][p + q + "_rate"] = sum(row[p + q] for row in chosen) / n
            result[group][k] = score
    info = {
        "panels": result,
        "max_abs_logit": max(r["max_abs_logit"] for r in comparisons),
        "max_relative_rms": max(r["relative_rms"] for r in comparisons),
        "vectors": sum(r["logit_vectors"] for r in comparisons),
        "argmax_differences": sum(r["fp32_argmax_differences"] for r in comparisons),
        "max_projected_contrast_inside": max(r["interior_patch_max_contrast"] for r in comparisons),
        "patch_only_changes_inside": sum(
            r["inside_changed"] for r in values if r["active"] == "patch"
        ),
        "main_prediction_digests_checked": 108,
    }
    return as_csv(values), as_csv(comparisons), info


def compare(record=False):
    a, b, doc = analyze()
    p = HOME / "DECOMPOSITION.csv"
    q = HOME / "ALGEBRA.csv"
    v = LOG / "DETAIL.json"
    if record:
        p.write_text(a)
        q.write_text(b)
        write(v, doc)
    else:
        assert a == p.read_text() and b == q.read_text() and doc == read(v)
    print({k: v for k, v in doc.items() if k != "panels"}, flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    setup()
    compare(args.record)
