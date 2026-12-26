"""A descriptive deployment map for four checked DOFA screens. No model selection."""

import argparse
import csv
import io
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
MA = ROOT.parents[1]
WAVE = MA / "ma-1079-dofa-wavelength-filter"
SENSOR = MA / "ma-1080-dofa-sensor-wavelength"

PANELS = {
    "matched": (
        WAVE / "matched",
        "EuroSAT・別々の地点",
        "accuracy",
        "native",
        "mirror",
        16,
    ),
    "mean": (
        WAVE / "mean_filter",
        "EuroSAT・同じ地点",
        "accuracy",
        "native",
        "mirror_dc",
        16,
    ),
    "urban": (SENSOR, "都市の土地被覆", "mIoU", "native", "mirror", 4),
    "chesapeake": (
        SENSOR / "chesapeake",
        "チェサピーク湾",
        "mIoU",
        "shared",
        "rotate",
        4,
    ),
}
LABELS = {
    "native": "公式 DOFA",
    "compiled": "事前保存",
    "mirror": "直交変換",
    "mirror_dc": "直交変換＋平均",
    "free": "自由な変換",
    "free_dc": "自由な変換＋平均",
    "rank8": "ランク8",
    "rank11": "ランク11",
    "rank8_dc": "ランク8＋平均",
    "rank8_ac": "ランク8＋市松模様",
    "rank9": "ランク9",
    "rank_r": "ランク8",
    "rank_equal": "ランク11",
    "rank_2r": "ランク16",
    "ls_map": "自由な変換",
    "private": "個別の重み",
    "constant": "一定の重み",
    "linear_nm": "波長で線形補間",
    "native_sensor": "公式＋補正",
    "independent": "機器別分類器",
    "embedding": "センサー別オフセット",
    "gate": "ゲート",
    "stationary": "固定角",
    "shared": "公式 DOFA",
    "rotate": "波長別の回転",
    "half_mix": "半数 A",
    "half_flip": "半数 B",
    "by_role": "帯域別分類器",
    "mean": "2出力の平均",
    "offset": "公式＋補正",
    "constant_S": "同じ向きで学習",
}
EXCLUDE = {"reverse", "inverse_fixed", "constant_fixed", "zero_fixed"}
MODES = ["bytes", "mac", "gen", "batch", "all"]


def js(path):
    return json.loads(path.read_text())


def checked(folder):
    v = js(folder / "VERIFICATION.json")
    expected = {
        WAVE / "matched": ("MA-1079", "AM-02"),
        WAVE / "mean_filter": ("MA-1079", "AM-04"),
        SENSOR: ("MA-1080", None),
        SENSOR / "chesapeake": ("MA-1080", "AM-01"),
    }
    if not (
        (v["experiment_id"], v.get("amendment")) == expected[folder]
        and v.get("verification_passed", folder.parent == WAVE) is True
        and v["tests"]["passed"] > 0
        and v["tests"]["failed"] == 0
        and v["serialization"]["byte_exact"]
        and v["metric_replay"]["checked"]
        and v["fresh_split_integrity_checked"]
    ):
        raise ValueError("only verified tables can be included")
    hashes = v.get("hashes", v.get("sha256", {}))
    for key in (
        ["RESULTS_CORE.csv", "runs/AUDIT.json"] if folder.parent == WAVE else ["RESULTS_CORE.csv"]
    ):
        if sha256((folder / key).read_bytes()).hexdigest() != hashes[key]:
            raise ValueError("file differs from verified record " + str(folder / key))
    return hashes["RESULTS_CORE.csv"]


def folded(data):
    """Represent one deployable bundle as a joint point on two lists."""
    assert len(data) == 2
    a, b = data
    assert a["bytes"] == b["bytes"] and a["stem"] == b["stem"] and a["mac"] == b["mac"]
    return {
        "a": a["quality"],
        "b": b["quality"],
        "n": a["n"],
        "m": b["n"],
        "bytes": a["bytes"],
        "stem": a["stem"],
        "mac": a["mac"],
        "generator_mac": a["genmac"],
        "gen_a": a["gen"],
        "gen_b": b["gen"],
        "batch_a": a["batch"],
        "batch_b": b["batch"],
        "p95_a": a["p95"],
        "p95_b": b["p95"],
    }


def cells(area, folder):
    old = area in ["matched", "mean"]
    path = folder / "RESULTS_CORE.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    db = defaultdict(list)
    keep = 0
    if old:
        meta = js(folder / "runs" / "AUDIT.json")
        groups = meta["lists"] if area == "mean" else meta["panels"]
        gens = meta["files"] if area == "mean" else meta["generators"]
    for r in rows:
        if r["method"] in EXCLUDE:
            continue
        if area == "matched":
            if not r["condition"].endswith(".matched"):
                continue
            cell = r["condition"][0]
        elif area == "mean":
            cell = r["condition"][-1]
        else:
            if not r["panel"].startswith("test-"):
                continue
            cell = r["panel"][-1]
        db[(r["method"], cell)].append(r)
        keep += 1
    output = {}
    for k in sorted({k for k, cell in db}):
        pair = []
        for side in "CD" if old else "LS":
            r = db[k, side]
            assert len(r) == (5 if area == "chesapeake" else 3)
            assert len({t["world_or_seed" if old else "seed"] for t in r}) == len(r)

            def invariant(name, r=r):
                assert len({a[name] for a in r}) == 1
                return float(r[0][name])

            if old:
                times = groups[side]["timing"][k]
                met = groups[side]["methods"][k]
                val = mean(float(a["primary_value"]) for a in r)
                assert {a["primary_metric"] for a in r} == {"accuracy"}
                cost = met["bytes"] if area == "mean" else met["bytes"]["matched"]
                assert int(invariant("serialized_bytes")) == cost
                mac = met["mac_batch16"] if area == "mean" else met["mac_per_batch16"]
                assert int(invariant("active_compute_proxy")) == mac
                item = {
                    "quality": val,
                    "bytes": cost,
                    "stem": gens[k]["bytes"],
                    "mac": mac,
                    "genmac": met["generator_mac"],
                    "gen": times["generator"]["median_ms"],
                    "batch": times["batch16"]["median_ms"],
                    "p95": times["batch16"]["p95_ms"],
                    "n": len(r),
                }
            else:
                amended = area == "chesapeake"
                item = {
                    "quality": mean(float(a["miou"]) for a in r),
                    "bytes": int(invariant("bytes")),
                    "stem": int(invariant("stem_bytes")),
                    "mac": int(invariant("batch4_mac")),
                    "genmac": int(invariant("generator_mac")),
                    "n": len(r),
                    "p95": invariant("batch_p95_ms"),
                    "gen": invariant("gen_median_ms" if amended else "gen_ms"),
                    "batch": invariant("batch_median_ms" if amended else "batch_ms"),
                }
            assert 0 <= item["quality"] <= 1 and item["bytes"] > item["stem"] > 0
            pair.append(item)
        left, right = "CD" if old else "LS"
        col = "world_or_seed" if old else "seed"
        assert {t[col] for t in db[k, left]} == {t[col] for t in db[k, right]}
        name = LABELS[k]
        if not old:
            name = {
                "mirror": "波長別の回転",
                "rank8": "ランク8＋平均",
                "private": "機器別分類器",
            }.get(k, name)
        if area == "matched" and k == "private":
            name = "個別の残差"
        output[k] = dict(**folded(pair), label=name, closed=k == "compiled")
    return output, keep


def vector(row, mode):
    # Smaller is better in all coordinates, retain both lists.
    result = [row["bytes"], -row["a"], -row["b"]]
    if mode in ("mac", "all"):
        result.append(row["mac"])
    if mode in ("gen", "all"):
        result.extend([row["gen_a"], row["gen_b"]])
    if mode in ("batch", "all"):
        result.extend([row["batch_a"], row["batch_b"]])
    if mode not in MODES:
        raise ValueError("invalid mode")
    return result


def dominance(left, right, mode):
    pairs = list(zip(vector(left, mode), vector(right, mode), strict=True))
    return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)


def front(rows, mode, open_only):
    db = {k: v for k, v in rows.items() if not (open_only and v["closed"])}
    return {k: sorted(m for m, u in db.items() if dominance(u, v, mode)) for k, v in db.items()}


def collect(study):
    folder, name, metric, native, candidate, batch = PANELS[study]
    digest = checked(folder)
    data, n = cells(study, folder)
    assert native in data and candidate in data
    ref = data[native]
    for r in data.values():
        r["da"] = 100 * (r["a"] - ref["a"])
        r["db"] = 100 * (r["b"] - ref["b"])
        r["worst_delta"] = min(r["da"], r["db"])
        r["saving"] = 100 * (1 - r["bytes"] / ref["bytes"])
        assert r["n"] == r["m"]
    assert abs(data["compiled"]["da"]) < 1e-12 and abs(data["compiled"]["db"]) < 1e-12
    bounds = {
        f"{axis}-{scope}": front(data, axis, scope == "dynamic")
        for scope in ["any", "dynamic"]
        for axis in MODES
    }
    return {
        "name": name,
        "metric": metric,
        "sides": ["C", "D"] if batch == 16 else ["Landsat", "Sentinel-2"],
        "native": native,
        "candidate": candidate,
        "batch": batch,
        "points": data,
        "dominators": bounds,
        "source": str(folder.relative_to(MA)),
        "sha256": digest,
        "scores_used": n,
    }


def csv_out(studies):
    flat = []
    for key, area in studies.items():
        for name, r in area["points"].items():
            flat.append(
                dict(
                    study=key,
                    method=name,
                    metric=area["metric"],
                    batch_size=area["batch"],
                    **r,
                    **{
                        k: (
                            "excluded"
                            if name not in v
                            else "dominated_by " + " ".join(v[name])
                            if v[name]
                            else "front"
                        )
                        for k, v in area["dominators"].items()
                    },
                )
            )
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(flat[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(flat)
    return s.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--review",
        action="store_true",
        help="Only print verified inputs while a study runs",
    )
    args = parser.parse_args()
    inputs = {}
    for key, (folder, *_) in PANELS.items():
        if args.review and "MA-XXX" in (folder / "VERIFICATION.json").read_text():
            continue
        v = inputs[key] = collect(key)
        print(key, len(v["points"]), v["scores_used"])
        for mode in ["bytes-any", "mac-dynamic", "batch-any"]:
            print(mode, [k for k, val in v["dominators"][mode].items() if not val])
    if args.review:
        return
    data = json.dumps(inputs, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    text = (ROOT / "template.html").read_text().replace("__FRONT__", data)
    record = {k: {t: v[t] for t in ["source", "scores_used", "sha256"]} for k, v in inputs.items()}
    outputs = {"FRONTIER.csv": csv_out(inputs), "DOFA.html": text}
    report = {
        "inputs": record,
        "points": sum(len(v["points"]) for v in inputs.values()),
        "scores": sum(v["scores_used"] for v in inputs.values()),
        "scopes": 2,
        "comparison_modes": MODES,
        "outputs": {k: sha256(v.encode()).hexdigest() for k, v in outputs.items()},
    }
    outputs["CHECK.json"] = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    for name, value in outputs.items():
        if args.check:
            assert (ROOT / name).read_text() == value
        else:
            (ROOT / name).write_text(value)


if __name__ == "__main__":
    main()
