"""Render all published method means without model imports or any data access."""

from pathlib import Path
import csv
import json
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def gather():
    protocol = read("PROTOCOL.json")
    decision = read("runs/DECISION.json")
    metrics = read("runs/METRICS.json")
    causal = read("runs/FIXED_MIRROR_HEAD.json")
    source = list(csv.DictReader((ROOT / "RESULTS_CORE.csv").open()))
    methods = protocol["controls"]
    out = {}
    for key, group in metrics.items():
        rows = {}
        for tag in methods:
            subset = [row for row in source if row["panel"] == key and row["method"] == tag]
            if not subset:
                assert tag == "compiled" and key.startswith("fit")
                continue
            assert len(subset) == 3
            one = subset[0]
            m = group["metrics"][tag]
            row = {
                name: (float(value) if value else None)
                for name, value in one.items()
                if name not in {"experiment_id", "panel", "method", "seed", "score_sha256"}
            }
            row.update(m)
            row["seeds"] = [float(v["miou"]) for v in subset]
            assert abs(statistics.mean(row["seeds"]) - m["miou"]) < 1e-12
            if tag in causal[key]:
                row["fixed"] = statistics.mean(v["miou"] for v in causal[key][tag].values())
            rows[tag] = row
        out[key] = dict(rows=rows, closest=group["best_simple"], full=group["best_uncompressed"])
    return dict(decision=decision, panels=out, sensors=protocol["data"]["sensors"])


def tables(data):
    headers = [
        "# MA-1080 · All measurements",
        "",
        "mIoU, token-majority mIoU and pixel accuracy are averages across three fixed heads. "
        "The difference column is the rotation minus the row. Its interval uses 2,000 paired "
        "resamples of the same nine scenes. The fixed-head column uses the rotation readout "
        "instead of the method's own. All ratios are fractions.",
        "",
    ]
    for key in ["test-L", "test-S", "fit-L", "fit-S"]:
        obj = data["panels"][key]
        headers += [
            f"## {key}",
            "",
            "| Method | mIoU | Token | Pixel | Difference [95%] | Fixed head | Full B | Stem B |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, r in obj["rows"].items():
            fixed = f"{r['fixed']:.5f}" if "fixed" in r else "–"
            lo, hi = r["mirror_ci"]
            headers.append(
                f"| {k} | {r['miou']:.5f} | {r['token_miou']:.5f} | {r['pixel_acc']:.5f} | "
                f"{r['mirror_delta']:+.5f} [{lo:+.5f}, {hi:+.5f}] | {fixed} | "
                f"{r['bytes']:,.0f} | {r['stem_bytes']:,.0f} |"
            )
        headers += [
            "",
            "| Method | Relative filter error | Patch error | Token feature error |",
            "|---|---:|---:|---:|",
        ]
        for k, r in obj["rows"].items():
            headers.append(
                f"| {k} | {r['kernel_rel']:.6f} | {r['patch_rel']:.6f} | {r['feature_rel']:.6f} |"
            )
        headers.append("")
        if key.startswith("test"):
            headers += [
                "| Method | Generation MACs | Batch MACs | Gen ms p50/p95 | Batch 4 ms p50/p95 | Images/s |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for k, r in obj["rows"].items():
                headers.append(
                    f"| {k} | {r['generator_mac']:,.0f} | {r['batch4_mac']:,.0f} | "
                    f"{r['gen_ms']:.4f} / {r['gen_p95_ms']:.4f} | "
                    f"{r['batch_ms']:.2f} / {r['batch_p95_ms']:.2f} | {r['ips']:.2f} |"
                )
            headers.append("")
    headers += ["## Gate audit", "", "| Gate | Landsat | Sentinel-2 |", "|---|---:|---:|"]
    checks = data["decision"]["checks"]
    for key in checks["L"]:
        headers.append(
            "| " + key + " | " + " | ".join("yes" if checks[s][key] else "no" for s in "LS") + " |"
        )
    return "\n".join(headers) + "\n"


if __name__ == "__main__":
    data = gather()
    (ROOT / "TABLES.md").write_text(tables(data))
    html = (ROOT / "reporting" / "template.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (ROOT / "EXPLORER.html").write_text(html.replace("__PAYLOAD__", payload))
