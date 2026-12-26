"""Generate per-seed core metrics from verified paid inference results."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "runs/audit.json").read_text())
assert json.loads((ROOT/"VERIFICATION.json").read_text())["decision"] == data["assessment"]["decision"]
rows = []
for r in data["records"]:
    c = r["cost"]
    click, like = (r["metrics"][k] for k in ("is_click", "is_like"))
    row = dict(condition="out_of_time", world_or_seed=r["seed"], method=r["method"],
               serialized_bytes=r["bytes"], train_tokens_or_examples=r["examples"],
               optimizer_updates=r["updates"], active_compute_proxy=c["dense_macs"],
               view_ops_per_event=c["view_ops_per_row"], view_ops_per_batch=c["view_ops_per_batch"],
               sin_cos_per_batch=c["sin_cos_per_batch"], wall_time_s=r["fit_s"],
               primary_metric="is_click AUC", primary_value=click["auc"],
               secondary_metric="is_like AUC", secondary_value=like["auc"],
               macro_auc=mean([click["auc"],like["auc"]]),
               click_ap=click["ap"], like_ap=like["ap"], click_logloss=click["logloss"],
               like_logloss=like["logloss"], **r["latency"],
               payload_sha256=r["sha256"], status_note="one time split, MAC per event, FP32 CPU")
    rows.append(row)
with (ROOT / "RESULTS_CORE.csv").open("w", newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for m in dict.fromkeys(r["method"] for r in rows):
    group = [r for r in rows if r["method"] == m]
    print(m, *(f"{mean(r[k] for r in group):.6f}" for k in
              ["primary_value","secondary_value","click_ap","like_ap","click_logloss",
               "like_logloss","serialized_bytes","qps","p95_ms","wall_time_s"]))
