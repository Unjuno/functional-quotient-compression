"""Consistency and evidence checks for separately labeled diagnostics and display inputs."""
import csv
import json
import math
from pathlib import Path

from data import ROOT,WORLDS,sha
from metrics import group
import run


def validate():
    files=[run.RUNS/f for f in ("audit.json","bootstrap.json","supplement.json","unknown_users.json","frontiers.json")]
    audit,boot,fold,cold,frontier=[json.loads(p.read_text()) for p in files]
    assert all(x["audit_sha256"]==sha(run.AUDIT) for x in (boot,fold,cold))
    assert fold["plan_sha256"]==sha(ROOT/"SUPPLEMENT.md") and fold["primary_unchanged"]
    assert cold["plan_sha256"]==sha(ROOT/"COLD_USER_DIAGNOSTIC.md") and cold["post_hoc"]
    assert frontier["exploratory"]
    f=run.check_freeze()
    chosen=f["selection"]["name"]
    assert chosen==frontier["selected"]==boot["methods"]["candidate"]==fold["selected"]
    idx=group(audit["records"])
    core=ROOT/"RESULTS_CORE.csv"
    means=ROOT/"PANEL_MEANS.csv"
    table=list(csv.DictReader(core.open()))
    assert len(table)==len(audit["records"])
    assert len({(r["condition"],r["world_or_seed"],r["method"]) for r in table})==len(table)
    for r in table:
        row=idx[r["condition"],int(r["world_or_seed"])][r["method"]]
        assert int(r["serialized_bytes"])==row["bytes"] and r["payload_sha256"]==row["sha256"]
        assert float(r["primary_value"])==row["metrics"]["tail"]["auc"]
        assert float(r["secondary_value"])==row["metrics"]["overall"]["loss"]
        assert float(r["qps"])==row["latency"]["qps"]
    seeds=f["seeds"]
    summary=list(csv.DictReader(means.open()))
    assert len(summary)*len(seeds)==len(table)
    for r in summary:
        reports=[idx[r["panel"],s][r["method"]] for s in seeds]
        assert abs(float(r["tail_auc"])-sum(m["metrics"]["tail"]["auc"] for m in reports)/len(seeds))<1.e-12
        assert all(int(r["bytes"])==m["bytes"] for m in reports)
    folded=adjusted=0
    for w in WORLDS:
        panel=w["name"]
        results=fold["panels"][panel]
        assert len(results["support"])==18 and len(results["folds"])==2*len(seeds)
        for r in results["folds"]:
            assert r["source_bytes"]==idx[panel,r["seed"]][r["name"]]["bytes"]
            assert r["replacement_bytes"]==idx[panel,r["seed"]]["replace.tail5.2048"]["bytes"]
            assert r["passed"]==(r["max_abs_delta"]<1e-5)
            assert len(r["replacement_sha256"])==64
            folded+=1
        for row in results["support"]:
            key=f'rotate.{row["allocation"]}.{row["budget"]}'
            assert row["positive"]+row["negative"]+row["zero"]==row["budget"]
            for seed in seeds:
                for k,v in row["served"].items():
                    assert idx[panel,seed][key]["metrics"][k]["served"]==v
        assert boot["panels"][panel]["requested"]==2000
        for ctrl,comp in boot["panels"][panel]["comparison"].items():
            assert comp["retained"]<=2000 and comp["retained"]>0
            lo,hi=comp["percentile95"]
            assert math.isfinite(lo) and math.isfinite(hi) and lo<=hi
            diffs=[]
            for seed in seeds:
                r=idx[panel,seed]
                diffs.append(r[chosen]["metrics"]["tail"]["auc"]-r[boot["methods"][ctrl]]["metrics"]["tail"]["auc"])
            assert abs(sum(diffs)/len(diffs)-comp["delta"])<1.e-12
    for r in cold["records"]:
        original=idx[r["panel"],r["seed"]][r["name"]]
        assert original["bytes"]==r["base_bytes"]
        assert all(r["original"][k]==v for k,v in original["metrics"].items())
        if "adjusted" in r:
            assert r["known_logits_identical"] and r["roundtrip_exact"]
            assert r["adjusted"]["known_user"]==r["original"]["known_user"]
            assert r["bytes"]>r["base_bytes"]+4*r["export_users"]+64
            adjusted+=1
    assert folded==12 and adjusted==18
    checks=dict(experiment_id="MA-1072",primary_unchanged=True,table_rows=len(table),
                method_panel_means=len(summary),reencodings=folded,
                all_reencodings_within_threshold=all(r["passed"] for v in fold["panels"].values() for r in v["folds"]),
                unknown_user_interventions=adjusted,bootstrap_intervals=8,
                evidence_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files+[core,means]},
                scope="Cross-file consistency. Logits checked at generation and in primary verifier.")
    run.save(ROOT/"SUPPLEMENT_VERIFICATION.json",checks)
    print(checks)


if __name__=="__main__":
    validate()
