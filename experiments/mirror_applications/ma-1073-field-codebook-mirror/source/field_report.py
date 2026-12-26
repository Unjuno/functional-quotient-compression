"""Rebuild all tabular results and the byte, throughput and quality frontiers."""
import argparse
import csv
import io
import json
from statistics import fmean
from itertools import groupby

from panels import ROOT, AUDIT, FREEZE, P


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def frontier(rows, dimensions):
    """Minimize all dimensions except those prefixed by +. Keep exact ties."""
    def point(row):
        return [(-row[k[1:]] if k.startswith("+") else row[k]) for k in dimensions]
    def dominates(a, b):
        return a != b and all(x <= y for x, y in zip(a, b))
    pts = [(r["method"], point(r)) for r in rows]
    return sorted(name for name, p in pts if not any(dominates(q, p) for _, q in pts))


def core_row(r, selected):
    folded = r["name"] == "folded"
    status = ("deployment of " + selected + " without retraining" if folded else
              "development selection" if selected == r["name"] else
              "empirical rate" if r["name"] == "prior" else "comparison")
    t, a, quality = r["time"], r["address"], r["metrics"]
    z = quality["overall"]
    row = dict(condition=r["panel"], world_or_seed=r["seed"], method=r["name"],
               serialized_bytes=r["bytes"], train_tokens_or_examples=r.get("examples", 0),
               optimizer_updates=r.get("updates", 0), active_compute_proxy=r["compute"]["macs"],
               wall_time_s=r["fold_ms"] / 1000 if folded else r["train_s"],
               primary_metric="AUC", primary_value=z["auc"], secondary_metric="BCE",
               secondary_value=z["loss"], status_note=status, epochs=r.get("epochs", 0),
               extra_ops=r["compute"]["extra"], cpu_qps=t["qps"], p50_ms=t["p50_ms"], p95_ms=t["p95_ms"],
               fallback_user_bce_delta=z["remove_user"], fallback_movie_bce_delta=z["remove_movie"],
               warm_user_bce_delta=quality["warm"]["remove_user"],
               warm_movie_bce_delta=quality["warm"]["remove_movie"],
               shared_rows=a.get("physical_rows"), common_pairs=a.get("common_pairs"),
               payload_sha256=r["sha256"], predictions_sha256=r["logit_sha256"],
               max_fold_logit_error=r.get("max_logit_delta"))
    for part in P["metrics"]["slices"]:
        for key in ("n", "positive", "auc", "loss"):
            row[part + "_" + key] = quality[part][key]
    return row


def summary(key, records):
    panel, method = key
    assert len({r["serialized_bytes"] for r in records}) == 1
    row = dict(panel=panel, method=method, serialized_bytes=records[0]["serialized_bytes"],
               seeds=len(records), epochs=records[0]["epochs"], macs=records[0]["active_compute_proxy"])
    for col in ("overall_auc", "overall_loss", "warm_auc", "warm_loss", "known_movie_only_auc",
                "seen_movie_tail_auc", "head_auc", "fallback_user_bce_delta", "fallback_movie_bce_delta",
                "cpu_qps", "p50_ms", "p95_ms", "wall_time_s"):
        vals = [r[col] for r in records]
        row[col] = fmean(vals) if None not in vals else None
    return row


def tables(a, selected):
    key = lambda r: (r["condition"], r["method"])
    rows = [core_row(r, selected) for r in a["records"] + a["folded"]]
    grouped = [summary(k, list(g)) for k, g in groupby(sorted(rows, key=key), key=key)]
    definitions = {
        "storage_auc": ["serialized_bytes", "+overall_auc"],
        "storage_loss": ["serialized_bytes", "overall_loss"],
        "storage_warm": ["serialized_bytes", "+warm_auc"],
        "storage_speed_auc": ["serialized_bytes", "+cpu_qps", "+overall_auc"],
        "storage_speed_loss": ["serialized_bytes", "+cpu_qps", "overall_loss"],
        "storage_speed_both_auc": ["serialized_bytes", "+cpu_qps", "+overall_auc", "+warm_auc"],
        "storage_speed_warm": ["serialized_bytes", "+cpu_qps", "+warm_auc"],
    }
    frontier_data = dict(dimensions=definitions, notes=[
        "Mean over seeds per panel. Minimize unless prefixed by +. Exact ties retained.",
        "Measured bytes and warm CPU throughput. QPS is sensitive to the runtime.",
        "Folded is a second deployment of the selected fit. Descriptive, with no uncertainty threshold.",
        "all includes the one-field movie prior, pairs requires serving both input roles."], panels={})
    for panel in sorted(a["parts"]):
        subset = [r for r in grouped if r["panel"] == panel]
        frontier_data["panels"][panel] = {
            group: {label: frontier(methods, dims) for label, dims in definitions.items()}
            for group, methods in [("all", subset), ("pairs", [r for r in subset if r["method"] != "prior"])]}
    return {"RESULTS_CORE.csv": as_csv(rows), "runs/summary.csv": as_csv(grouped),
            "runs/frontiers.json": json.dumps(frontier_data, indent=2, sort_keys=True, allow_nan=False) + "\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    doc = json.loads(AUDIT.read_text())
    outputs = tables(doc, json.loads(FREEZE.read_text())["selection"])
    for path, content in outputs.items():
        if args.check:
            assert (ROOT / path).read_bytes() == content.encode(), path
        else:
            (ROOT / path).write_bytes(content.encode())
        print(path, len(content))
