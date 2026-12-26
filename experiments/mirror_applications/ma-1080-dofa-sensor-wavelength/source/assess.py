"""Preregistered paired scene aggregation and outcome. No token independence assumption."""

from collections import defaultdict
import csv
from io import StringIO
import numpy as np
import torch

from settings import P, SENSORS, NAMES, HERE, DEST, RUN, write
from features80 import loaded, feature_key
from readout import miou, score

SIMPLE = ["rank8", "embedding", "gate", "stationary", "free"]
QUALITY = ["native", "native_sensor", "independent"]
SEEDS = list(map(str, P["fresh"]["worlds_or_seeds"]))


def bootstrap(cms, draws):
    """One set of scene multiplicities for all methods and all readouts."""
    a = np.asarray(cms, dtype=np.float64)
    _, scenes = a.shape[:2]
    counts = np.column_stack([(draws == i).sum(1) for i in range(scenes)])
    totals = np.einsum("rg,sgij->rsij", counts, a)
    return miou(totals).mean(1)


def interval(delta):
    return np.quantile(delta, [0.025, 0.975]).tolist()


def aggregate(core, matrices):
    groups = defaultdict(list)
    for row in core:
        groups[(row["panel"], row["method"])].append(row)
    out = {}
    for panel in sorted({p for p, m in groups}):

        def avg(k, field="miou", panel=panel):
            return float(np.mean([r[field] for r in groups[panel, k]]))

        methods = [k for k in NAMES if (panel, k) in groups]
        means = {k: avg(k) for k in methods}
        groups_count = len(matrices[panel]["native"][0])
        draws = np.random.default_rng(108040).integers(0, groups_count, (2000, groups_count))
        dist = {k: bootstrap(matrices[panel][k], draws) for k in methods}
        best = max(SIMPLE, key=means.get)
        quality = max(QUALITY, key=means.get)
        info = {}
        for k in methods:
            cms = np.array(matrices[panel][k]).sum(1)
            tp = np.diagonal(cms, axis1=1, axis2=2)
            union = cms.sum(1) + cms.sum(2) - tp
            info[k] = dict(
                miou=means[k],
                pixel_acc=avg(k, "pixel_acc"),
                token_miou=avg(k, "token_miou"),
                class_iou=[
                    float((a / b).mean()) if (b > 0).all() else None for a, b in zip(tp.T, union.T)
                ],
                mirror_delta=means["mirror"] - means[k],
                mirror_ci=interval(dist["mirror"] - dist[k]),
                rank8_delta=means["rank8"] - means[k],
                rank8_ci=interval(dist["rank8"] - dist[k]),
            )
        out[panel] = dict(
            metrics=info,
            best_simple=best,
            best_uncompressed=quality,
            held="test" in panel,
            paired_scene_bootstrap=dict(count=2000, seed=108040, groups=groups_count),
            mirror_best_envelope_ci=interval(
                dist["mirror"] - np.max([dist[k] for k in SIMPLE], axis=0)
            ),
        )
    return out


def gate(panels, metrics, rows):
    checks = {}
    for sensor in SENSORS:
        key = "test-" + sensor
        info = metrics[key]
        m = info["metrics"]
        facts = panels["test"]["facts"]
        y = {r["method"]: r for r in rows if r["panel"] == key}
        mirror, native = y["mirror"], y["native"]
        counts = np.array(panels["test"]["valid_per_scene"])
        support = (
            sum(v > 0 for v in facts["class_support"]) >= 5
            and facts["tiles"] >= 50
            and int(np.count_nonzero(counts)) >= 8
            and m["native"]["miou"] >= 0.15
        )
        best = m[info["best_simple"]]
        quality = m[info["best_uncompressed"]]
        gates = dict(
            support=support,
            better_simple=best["mirror_delta"] >= 0.005,
            beats_reversal=m["reverse"]["mirror_delta"] >= 0.005,
            preserves=quality["mirror_delta"] >= -0.01,
            lower_bytes=mirror["bytes"] <= native["bytes"] * 0.85,
            near_gate_bytes=mirror["bytes"] <= y["gate"]["bytes"] * 1.01,
            confidence=best["mirror_ci"][0] > 0,
            gen=mirror["gen_ms"] <= native["gen_ms"],
            batch=mirror["batch_ms"] <= min(native["batch_ms"], y["gate"]["batch_ms"]) * 1.1,
        )
        checks[sensor] = {k: bool(v) for k, v in gates.items()}
    if not all(c["support"] for c in checks.values()):
        decision = "NOT ESTABLISHED"
    elif all(all(c.values()) for c in checks.values()):
        decision = "PASS"
    elif all(
        all(v for k, v in c.items() if k not in ("confidence", "gen", "batch")) for c in checks.values()
    ):
        decision = "PROMISING"
    else:
        decision = "FAIL"
    return dict(decision=decision, checks=checks)


def rates(dev, tag, seed):
    models = dev["models"]
    trunk = models["trunk"]["bytes"]
    generator = models["gens"][tag]["bytes"]
    head = dev["heads"][tag][seed]["bytes"]
    return dict(
        bytes=trunk + generator + head, stem_bytes=generator, trunk_bytes=trunk, head_bytes=head
    )


def csv_text(rows):
    s = StringIO()
    writer = csv.DictWriter(s, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue()


@torch.inference_mode()
def evaluate(dev, panels, clock, dest=DEST):
    core, matrices, details = [], {}, {}
    for ctx, ps in panels.items():
        labels = loaded(dest, ps["counts"])
        y, ix = labels["y"], labels["scene"]
        ps["valid_per_scene"] = [int(y[ix == i].sum()) for i in range(int(ix.max()) + 1)]
        for sensor in SENSORS:
            key = ctx + "-" + sensor
            matrices[key], details[key] = {}, {}
            for tag in NAMES:
                if ctx == "fit" and tag == "compiled":
                    continue
                record = ps["features"][sensor][feature_key(tag)]
                x = loaded(dest, record)["x"]
                matrices[key][tag], details[key][tag] = [], {}
                for seed in SEEDS:
                    head = loaded(dest, dev["heads"][tag][seed])
                    result = score(x, y, ix, head, sensor)
                    matrices[key][tag].append(result["scenes"])
                    details[key][tag][seed] = result
                    tm = clock["clock"][sensor]
                    g, b = tm["gen"][tag], tm["batch4"][tag]
                    wall = dict(
                        gen_ms=g["median_ms"],
                        gen_p95_ms=g["p95_ms"],
                        batch_ms=b["median_ms"],
                        batch_p95_ms=b["p95_ms"],
                        ips=b["images_s"],
                    )
                    if ctx == "fit":
                        wall = {k: "" for k in wall}
                    core.append(
                        dict(
                            experiment_id=P["experiment_id"],
                            panel=key,
                            method=tag,
                            seed=seed,
                            miou=result["miou"],
                            pixel_acc=result["pixel_acc"],
                            token_miou=result["token_miou"],
                            **rates(dev, tag, seed),
                            **wall,
                            **clock["macs"][tag],
                            kernel_rel=record["rel_error"]["kernel"],
                            patch_rel=record["rel_error"]["patch"],
                            feature_rel=record["rel_error"]["feature"],
                            score_sha256=result["pred_sha256"],
                        )
                    )
    metrics = aggregate(core, matrices)
    decision = gate(panels, metrics, core)
    return core, details, metrics, decision


def report(dev, panels, clock, dest=DEST):
    rows, scores, metrics, decision = evaluate(dev, panels, clock, dest)
    write(RUN / "SCORES.json", scores)
    write(RUN / "METRICS.json", metrics)
    write(RUN / "DECISION.json", decision)
    (HERE / "RESULTS_CORE.csv").write_text(csv_text(rows))
    print(decision)
    for k, row in metrics.items():
        print(k, {m: round(v["miou"], 5) for m, v in row["metrics"].items()})
