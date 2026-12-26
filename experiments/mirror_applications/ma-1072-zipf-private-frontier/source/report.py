"""Render audit results and descriptive frontiers from checked records only."""
import csv
import json
from statistics import mean

from data import P, ROOT, sha
from metrics import group
from model import SIZES
from run import AUDIT, RUNS


def csv_table(path,rows):
    with path.open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def record(row,primary):
    x=row["private"] or {}
    y=row["metrics"]
    b=row["base"]
    fixed=sum(x.get(k,0.) for k in ("embedding_s","rank_s","index_s"))
    return dict(condition=row["panel"],world_or_seed=row["seed"],method=row["name"],
                primary_selected=row["name"]==primary,allocation=row["allocation"] or "none",
                budget=row["budget"],serialized_bytes=row["bytes"],
                train_tokens_or_examples=b["examples"]+x.get("examples",0),
                optimizer_updates=b["updates"]+x.get("updates",0),
                base_epochs=b["epochs"],base_updates=b["updates"],base_s=b["train_s"],
                private_examples=x.get("examples",0),private_updates=x.get("updates",0),
                private_fit_s=x.get("train_s",0.),rank_all_allocations_s=x.get("rank_s",0.),
                frozen_embedding_precompute_s=x.get("embedding_s",0.),selected_lookup_s=x.get("index_s",0.),
                wall_time_s=b["train_s"]+fixed+x.get("train_s",0.),
                eval_with_codec_s=row["eval_with_codec_s"],
                active_compute_proxy=row["cost"]["macs"],extra_operations=row["cost"]["extra"],
                primary_metric="count <=5 ROC AUC",primary_value=y["tail"]["auc"],
                secondary_metric="overall logloss",secondary_value=y["overall"]["loss"],
                **{k+"_"+name:value for k in sorted(y) for name,value in sorted(y[k].items())},
                **row["latency"],payload_sha256=row["sha256"],
                status_note="per-query MACs. Standalone cost recharges DHE training and all allocator preprocessing")


def frontier(rows,scope):
    # Minimize bytes and loss, maximize tail AUC, head AUC and (optionally) throughput.
    def vector(r):
        return (-r["bytes"],r["tail_auc"],r["head_auc"],-r["loss"],r["qps"])
    candidates=[r for r in rows if scope=="all" or r["method"].split(".")[0] in SIZES or r["method"]=="dhe"]
    values={r["method"]:vector(r) for r in candidates}
    output={}
    for title,dimensions in (("quality_bytes",4),("quality_bytes_speed",5)):
        def leaders(v):
            return [m for m,q in values.items() if all(a>=b for a,b in zip(q[:dimensions],v[:dimensions]))
                    and any(a>b for a,b in zip(q[:dimensions],v[:dimensions]))]
        output[title]={k:leaders(v) for k,v in values.items()}
    return output


def report():
    data=json.loads(AUDIT.read_text())
    ver=json.loads((ROOT/"VERIFICATION.json").read_text())
    assert ver["evidence_sha256"]==sha(AUDIT) and ver["decision"]==data["assessment"]["decision"]
    records=data["records"]
    selected=data["selection"]["name"]
    flat=[record(row,selected) for row in records]
    csv_table(ROOT/"RESULTS_CORE.csv",flat)
    rows=[]
    fronts={}
    for panel in ("A","B"):
        by_name={}
        for r in flat:
            if r["condition"]==panel:
                by_name.setdefault(r["method"],[]).append(r)
        stats=[]
        for name,grouped in sorted(by_name.items()):
            assert len(grouped)==len(P["fresh"]["seeds"])
            def avg(k):
                values=[r[k] for r in grouped]
                return mean(values) if None not in values else None
            stats.append(dict(panel=panel,method=name,selected=name==selected,bytes=avg("serialized_bytes"),
                              tail_auc=avg("tail_auc"),tail_loss=avg("tail_loss"),
                              warm_auc=avg("warm_tail_auc"),cold_auc=avg("cold_auc"),
                              head_auc=avg("head_auc"),head_loss=avg("head_loss"),
                              loss=avg("overall_loss"),auc=avg("overall_auc"),qps=avg("qps"),
                              p95_ms=avg("p95_ms"),wall_s=avg("wall_time_s"),
                              tail_served=avg("tail_served"),all_served=avg("overall_served")))
        fronts[panel]={}
        for scope in ("all","dhe_variants"):
            cells=frontier(stats,scope)
            fronts[panel][scope]={title:{"nondominated":[k for k,v in table.items() if not v],
                                "dominators_of_selection":table[selected]} for title,table in cells.items()}
        rows.extend(stats)
    csv_table(ROOT/"PANEL_MEANS.csv",rows)
    (RUNS/"frontiers.json").write_text(json.dumps(dict(axes=["bytes","tail_auc","head_auc","overall_loss","qps"],
                aggregation="Arithmetic mean of three seeds per panel. QPS only in quality_bytes_speed.",
                exploratory=True,selected=selected,fronts=fronts),sort_keys=True,indent=2)+"\n")
    print(len(flat),"per-seed records",len(rows),"method-panel means",selected)


if __name__=="__main__":
    report()
