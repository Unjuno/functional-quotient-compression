"""CPU observations, conditional deployment comparisons and Pareto frontiers."""
import argparse
import csv
import io
import json
from statistics import fmean

from cohorts import PANELS, ROOT, AUDIT, TIMES, CHOICE, BUDGETS, OPS
from serving import NAMES, cached, direct


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def frontier(rows, dims):
    def point(r):
        return tuple(-r[k[1:]] if k.startswith("+") else r[k] for k in dims)
    pts = [(r["method"], point(r)) for r in rows]
    return sorted(m for m, a in pts if not any(a != b and all(x <= y for x, y in zip(b, a)) for _, b in pts))


def build(a, times, f):
    g = {(r["panel"], r["seed"], r["name"]): r for r in a["records"]}
    t = {(r["panel"], r["seed"], r["name"], r["batch"]): r for r in times}
    assert len(g) == len(NAMES) * 6 and len(t) == len(g) * 3
    records = []
    for (panel, seed, name), r in sorted(g.items()):
        source = r["source"] or name
        private = "." in source
        served = name.startswith("stored.")
        fit = g[panel, seed, source]["fit"]
        base = g[panel, seed, "dhe"]["fit"] if private else {}
        cost = r["compute"]
        k = int(name.split(".")[-1]) if "." in name else 0
        scores = r["metrics"]
        total = scores["overall"]
        replay = r["replay"] or {}
        row = dict(condition=panel, world_or_seed=seed, method=name, serialized_bytes=r["bytes"],
                   train_tokens_or_examples=fit["examples"] + base.get("examples", 0),
                   optimizer_updates=fit["updates"] + base.get("updates", 0),
                   active_compute_proxy=cost["macs"], wall_time_s=fit["train_s"] + base.get("train_s", 0.),
                   primary_metric="auc", primary_value=total["auc"], secondary_metric="BCE",
                   secondary_value=total["loss"], status_note="CPU, inherited source fit" if served else "CPU, direct",
                   training_source=source, hot_budget=k, resident_bytes=r["resident"],
                   shared_embedding_s=fit.get("shared_embedding_s", 0.), shared_index_s=fit.get("shared_index_s", 0.),
                   conversion_s=r["conversion_s"], write_s=r["write_s"], decoder_rows=cost["decoder_rows"],
                   auxiliary_compute=cost["extra"], samples=total["n"], hot_hits=r["hits"],
                   max_logit_error=replay.get("max_logit_difference"), miss_error=replay.get("max_miss_difference"),
                   sha256=r["sha256"], logit_sha256=r["logit_sha256"])
        for part, item in sorted(scores.items()):
            for metric in ("n", "positive", "auc", "loss"):
                row[part + "_" + metric] = item[metric]
        for batch in (1, 64, 512):
            latency = t[panel, seed, name, batch]
            for metric in ("p50_ms", "p95_ms", "p99_ms", "qps", "table_hits", "requests"):
                row[f"{metric}_{batch}"] = latency[metric]
        records.append(row)
    summary = []
    comparisons = []
    for w in PANELS:
        panel = w["name"]
        for name in NAMES:
            grp = [r for r in records if r["condition"] == panel and r["method"] == name]
            assert len(grp) == 3 and len({r["serialized_bytes"] for r in grp}) == 1
            row = dict(panel=panel, method=name, bytes=grp[0]["serialized_bytes"], resident=grp[0]["resident_bytes"],
                       hit_rate=grp[0]["hot_hits"] / grp[0]["samples"],
                       macs=grp[0]["active_compute_proxy"], decoder_rows=grp[0]["decoder_rows"])
            metrics = ["overall_auc", "overall_loss", "seen_auc", "cold_auc", "wall_time_s",
                       "conversion_s", "hit1024_auc", "miss1024_auc"]
            metrics += [f"{key}_{b}" for b in (1, 64, 512) for key in ("qps", "p50_ms", "p95_ms", "p99_ms")]
            for key in metrics:
                row[key] = fmean(r[key] for r in grp) if all(r[key] is not None for r in grp) else None
            summary.append(row)
        for seed in f["seeds"]:
            for k in BUDGETS:
                for op in ["dhe", *OPS]:
                    src, target = direct(op, k), cached(op, k)
                    lazy, packed = g[panel, seed, src], g[panel, seed, target]
                    for batch in (1, 64, 512):
                        old, new = t[panel, seed, src, batch], t[panel, seed, target, batch]
                        saved = 1 / old["qps"] - 1 / new["qps"]
                        diff = {m: packed["metrics"]["overall"][m] - lazy["metrics"]["overall"][m]
                                for m in ("auc", "loss")}
                        comparisons.append(dict(panel=panel, seed=seed, budget=k, op=op, batch=batch,
                            bytes_delta=packed["bytes"] - lazy["bytes"], rate=packed["bytes"] / lazy["bytes"],
                            trace_hit_rate=new["table_hits"] / new["requests"], speedup=new["qps"] / old["qps"],
                            p99_ratio=new["p99_ms"] / old["p99_ms"], p95_ratio=new["p95_ms"] / old["p95_ms"],
                            auc_delta=diff["auc"], bce_delta=diff["loss"],
                            conversion_break_even_queries=packed["conversion_s"] / saved if saved > 0 else None))
    axes = dict(rate_auc=["bytes", "+overall_auc"], rate_loss=["bytes", "overall_loss"],
                rate_auc_512=["bytes", "+overall_auc", "+qps_512"],
                rate_auc_p99_512=["bytes", "+overall_auc", "p99_ms_512"],
                rate_auc_1=["bytes", "+overall_auc", "+qps_1"])
    fronts = {}
    for w in PANELS:
        panel = w["name"]
        fronts[panel] = {}
        for family in ["all", "two_fields", "generated"]:
            sample = [r for r in summary if r["panel"] == panel and
                      (family == "all" or (family == "two_fields" and r["method"] != "prior")
                       or (family == "generated" and (r["method"] == "dhe" or "." in r["method"])))]
            fronts[panel][family] = {k: frontier(sample, dims) for k, dims in axes.items()}
    return {"RESULTS_CORE.csv": csv_bytes(records), "runs/summary.csv": csv_bytes(summary),
            "runs/paired.csv": csv_bytes(comparisons),
            "runs/frontiers.json": (json.dumps(dict(axes=axes, panels=fronts), sort_keys=True, indent=2) + "\n").encode()}


def check(write=False):
    a, times, f = [json.loads(p.read_text()) for p in (AUDIT, TIMES, CHOICE)]
    for name, data in build(a, times["records"], f).items():
        if write:
            (ROOT / name).write_bytes(data)
        else:
            assert (ROOT / name).read_bytes() == data
        print(name, len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    check(parser.parse_args().write)
