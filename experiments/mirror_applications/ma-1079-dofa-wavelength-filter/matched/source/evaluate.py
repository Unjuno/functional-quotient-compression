"""Run the separately frozen paid-readout amendment once."""
import csv
import gc
from time import perf_counter
import numpy as np
import torch

from common import (METHODS, read, check, digest, dump, get, write, setup)
from shared import (HERE, TRACE, SPEC, DEST, PAID, LISTS, load_pair, paid,
                    verify_freeze, open_matched, features)
from holdout import sample
from readouts import train_heads, evaluate_heads, size, MODES
from model import Generator
from probe import scores
from factors import compile_catalog, kernel_stats, relative
from spatial import pixels, standardize
from gates import bootstrap
from timing import timed, macs, trunk_macs
from judge import summarize


def table(report):
    columns = ("condition,world_or_seed,method,serialized_bytes,train_tokens_or_examples,"
               "optimizer_updates,active_compute_proxy,wall_time_s,primary_metric,primary_value,"
               "secondary_metric,secondary_value,status_note")
    with (HERE/"RESULTS_CORE.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns.split(","))
        for k, p in report["panels"].items():
            for method, row in p["methods"].items():
                for mode, entries in row["scores"].items():
                    for s, h in entries.items():
                        real_seed = report["heads"][s]["source"]["seed"] if mode == "source" else s
                        w.writerow([k+"."+mode, real_seed, method, row["bytes"][mode],
                                   1760 if mode == "source" else 3520, 0, row["mac_per_batch16"],
                                   row["sweep_s"], "accuracy", h["accuracy"], "macro_f1", h["macro_f1"],
                                   "Shared features per generator and panel. Head training count covers both lists."])


@torch.inference_mode()
def run():
    start = perf_counter()
    frozen = verify_freeze()
    (trunk, stats, _), native = load_pair()
    files = {k: v for k, v in PAID["generators"].items() if k != "compiled"}
    models = {k: Generator(paid(row)) for k, row in files.items()}
    open_matched()
    head, records, dispatch = train_heads(DEST)
    overhead = {m: size(records, dispatch, m) for m in MODES}
    files["compiled"], offline = compile_catalog(DEST, native, LISTS)
    models["compiled"] = Generator(check(DEST/"compiled.st", files["compiled"]["sha256"]))
    panels, extra = sample()
    report = dict(experiment_id="MA-1079", amendment="AM-02", selected=frozen["selected"],
                  tracker=get(TRACE/"AUDIT_OPENED.json"), trunk=PAID["trunk"],
                  generators=files, heads=records, instructions=dispatch, overhead=overhead,
                  catalog_offline_s=offline, panels={})
    for key, p in panels.items():
        rec = dict(sites=p.facts(), distances=extra[key], methods={})
        print(key, rec["sites"], rec["distances"], flush=True)
        nm = LISTS[key]
        x, y = standardize(pixels(p), SPEC["data"][key], stats), torch.from_numpy(p.labels)
        paired = {}
        for name in METHODS:
            gen = models[name]
            z, sec = features(trunk, x, gen(nm))
            assert torch.isfinite(z).all()
            if name == "native":
                ref = z
            if name == "compiled":
                assert torch.equal(z, ref)
            paired[name] = np.stack([(scores(z, h[key]).argmax(1)==y).numpy() for h in head.values()])
            pred = evaluate_heads(z, y, head, key)
            path = DEST/f"{key}-{name}.st"
            artifact = dump(path, dict(features=z, labels=y), split=key, method=name)
            payload = {m: PAID["trunk"]["bytes"] + files[name]["bytes"] + overhead[m] for m in MODES}
            gen_mac = macs(name, PAID["chosen"]["rank"], len(nm))
            rec["methods"][name] = dict(artifact=artifact, scores=pred, bytes=payload,
                                     sweep_s=sec, kernel=kernel_stats(gen, native, nm),
                                     feature_relative=relative(z, ref), generator_mac=gen_mac,
                                     mac_per_batch16=gen_mac + 16*trunk_macs(len(nm)))
            print(key, name, round(sec, 3), flush=True)
        rec["paired"] = bootstrap(paired, p.cells, 107970+int(key == "D"))
        gc.collect()
        rec["timing"], rec["order"] = timed(trunk, models, x[:16], nm,
                                              next(iter(head.values()))[key], 107980+int(key=="D"))
        report["panels"][key] = rec
        write(DEST/f"panel-{key}.json", rec)
        print(key, "complete", flush=True)
    report["wall_s"] = perf_counter()-start
    verdict = summarize(report)
    write(TRACE/"AUDIT.json", report)
    write(TRACE/"DECISION.json", verdict)
    table(report)
    print(verdict["decision"])
    for k,v in verdict["panels"].items():
        print(k, v["best"], v["gap"], v["gates"])


if __name__ == "__main__":
    setup()
    run()
