"""Read-only summaries for both tasks and a checked offline comparison."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from extra import extras

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
LABELS = {
    "shared": "共通",
    "half_mix": "半数 A",
    "half_flip": "半数 B",
    "private": "機器別",
    "by_role": "帯域別",
    "mean": "2出力の平均",
    "offset": "機器別の補正",
    "compiled": "2リスト事前保存",
    "rank8": "低ランク＋平均",
    "gate": "ゲート",
    "free": "自由な 2×2",
    "rotate": "機器別の回転",
    "constant_S": "同じ向きで学習",
    "inverse_fixed": "逆向きで推論",
    "constant_fixed": "同じ向きで推論",
    "zero_fixed": "回転なしで推論",
}
OLD = {
    "shared": "native",
    "private": "independent",
    "rank8": "rank8",
    "compiled": "compiled",
    "free": "free",
    "gate": "gate",
    "rotate": "mirror",
    "inverse_fixed": "reverse",
    "offset": "native_sensor",
}


def read(name):
    return json.loads((ROOT / name).read_text())


def measure(root):
    groups = defaultdict(list)
    with (root / "RESULTS_CORE.csv").open() as f:
        for r in csv.DictReader(f):
            groups[(r["panel"], r["method"])].append(r)
    out = {}
    for (p, k), rows in groups.items():
        rows.sort(key=lambda r: int(r["seed"]))
        seeds = [float(t["miou"]) for t in rows]
        slope = {
            key: (float(value) if value else None)
            for key, value in rows[0].items()
            if key
            in {
                "bytes",
                "head_bytes",
                "stem_bytes",
                "gen_median_ms",
                "head_median_ms",
                "batch_median_ms",
                "batch_p95_ms",
                "ips",
                "gen_ms",
                "batch_ms",
                "batch4_mac",
            }
        }
        assert len({t["bytes"] for t in rows}) == 1
        out.setdefault(p, {})[k] = dict(miou=mean(seeds), seeds=seeds, **slope)
    return out


def gather():
    data = measure(ROOT)
    old = measure(PARENT)
    with (PARENT / "CROSS.csv").open() as f:
        cross = {(v["panel"], v["condition"]): float(v["miou"]) for v in csv.DictReader(f)}
    status = read("runs/DECISION.json")
    metrics = read("runs/METRICS.json")
    assert set(old) == set(data) == set(metrics)
    for key, rows in data.items():
        for tag, row in rows.items():
            assert len(row["seeds"]) == 5
            assert abs(row["miou"] - metrics[key]["mean"][tag]) < 1.0e-12
            if tag in OLD:
                row["urban"] = old[key][OLD[tag]]["miou"]
            else:
                match = {
                    "by_role": "by_role",
                    "mean": "mean",
                    "constant_fixed": "u_const_S",
                    "zero_fixed": "u_zero",
                }
                row["urban"] = cross[key, match[tag]] if tag in match else None
        assert (
            abs(
                metrics[key]["mean"]["limited"]
                - 0.5 * (rows["half_mix"]["miou"] + rows["half_flip"]["miou"])
            )
            < 1.0e-12
        )
    return dict(status=status, labels=LABELS, rows=data, metrics=metrics, **extras(data))


def emit(data):
    out = [
        "# AM-01 · Complete per-policy results",
        "",
        (
            "Each mIoU is an arithmetic mean over five heads or pairs. "
            "One row uses one full file for the classifier and dispatch. Both equal-exposure single-head "
            "conditions are reported independently. The limited contrast averages scores across these "
            "conditions. No output ensemble is included in that contrast."
        ),
        "",
    ]
    for k in ["test-L", "test-S", "fit-L", "fit-S"]:
        rows = data["rows"][k]
        out += [
            "## " + k,
            "",
            "| Policy | 108111 | 108112 | 108113 | 108114 | 108115 | Mean | Total B | Head B |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for tag in LABELS:
            if tag not in rows:
                continue
            row = rows[tag]
            fields = [f"{v:.5f}" for v in row["seeds"] + [row["miou"]]]
            out.append(
                f"| {tag} | "
                + " | ".join(fields)
                + f" | {row['bytes']:,.0f} | {row['head_bytes']:,.0f} |"
            )
        out += ["", "| Difference | mIoU delta | Paired 95% interval |", "|---|---:|---:|"]
        for pair, info in data["metrics"][k]["contrasts"].items():
            lo, hi = info["ci"]
            name = " minus ".join(pair.split("-"))
            out.append(f"| {name} | {info['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
        out.append("")
        if k.startswith("test"):
            out += [
                "| Policy | Generate ms | Classify 193 ms | 4 images p50 / p95 ms | Images/s | Batch MACs |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for tag in LABELS:
                r = rows[tag]
                out.append(
                    f"| {tag} | {r['gen_median_ms']:.4f} | {r['head_median_ms']:.3f} | "
                    f"{r['batch_median_ms']:.2f} / {r['batch_p95_ms']:.2f} | {r['ips']:.2f} | "
                    f"{r['batch4_mac']:,.0f} |"
                )
            out.append("")
    return "\n".join(out)


def main():
    data = gather()
    screen = (ROOT / "reporting" / "template.html").read_text()
    serial = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = screen.replace("__DATA__", serial)
    for name, content in [("EXPLORER.html", html), ("TABLES.md", emit(data))]:
        if "--check" in sys.argv:
            assert (ROOT / name).read_text() == content
        else:
            (ROOT / name).write_text(content)
        print(name, len(content.encode()))


if __name__ == "__main__":
    main()
