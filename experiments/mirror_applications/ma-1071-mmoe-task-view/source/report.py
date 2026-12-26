"""Regenerate checked per-seed table including three held geographic cells."""
import csv
import json

from data import ROOT, sha
from run import AUDIT

evidence = json.loads(AUDIT.read_text())
verification = json.loads((ROOT/"VERIFICATION.json").read_text())
assert verification["evidence_sha256"]==sha(AUDIT)
assert verification["decision"]==evidence["assessment"]["decision"]
rows = []
for row in evidence["records"]:
    stats = row["metrics"]
    out = dict(condition="all_train_facets_reference" if row["full_supervision"] else "six_cell_training",
               world_or_seed=row["seed"],method=row["method"],serialized_bytes=row["bytes"],
               train_tokens_or_examples=row["examples"],train_labels=row["labels"],
               optimizer_updates=row["updates"],active_compute_proxy=row["cost"]["dense_macs"],
               extra_ops=row["cost"]["extra"],wall_time_s=row["fit_s"],eval_time_s=row["eval_s"],
               primary_metric="held mean loss",primary_value=stats["held"]["loss"],
               secondary_metric="held mean ROC AUC",secondary_value=stats["held"]["auc"],
               seen_loss=stats["seen"]["loss"],seen_auc=stats["seen"]["auc"],
               **row["time"],payload_sha256=row["sha256"],
               status_note="5 epochs on one interaction-disjoint split, MAC per 3 scores")
    for idx,label in zip(("00","11","22"),("south_overall","central_food","north_service")):
        out.update({label+"_"+k:v for k,v in stats["cells"][idx].items()})
    rows.append(out)
with (ROOT/"RESULTS_CORE.csv").open("w",newline="") as f:
    w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(len(rows),"verified fits")
