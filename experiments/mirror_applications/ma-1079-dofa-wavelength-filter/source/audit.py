"""Single-use frozen test with local hash-addressed intermediates."""
import csv
import gc
from time import perf_counter
import numpy as np
import torch

from common import (P, METHODS, WORK, ROOT, RUNS, check, get, dump, read, setup, frozen,
                    open_audit, wavelengths, write)
from factors import relative, kernel_stats, compile_catalog
from model import Generator, load_trunk, features
from spatial import panels, pixels, standardize
from probe import export_heads, scores, metrics
from timing import timed, macs, trunk_macs
from gates import bootstrap, decision


def table(result, verdict):
    fields = ("condition,world_or_seed,method,serialized_bytes,train_tokens_or_examples,"
              "optimizer_updates,active_compute_proxy,wall_time_s,primary_metric,primary_value,"
              "secondary_metric,secondary_value,status_note").split(",")
    with (ROOT / "RESULTS_CORE.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for name, panel in result["panels"].items():
            for m, v in panel["methods"].items():
                for seed, a in v["seeds"].items():
                    w.writerow([name, seed, m, v["total_bytes"], result["heads"][seed]["examples"],
                                0, v["mac_per_batch16"], v["feature_wall_s"], "accuracy", a["accuracy"],
                                "macro_f1", a["macro_f1"], "shared frozen features for three heads. " +
                                verdict["decision"] + ". See AUDIT.json for fitting and dynamic clocks."])


def evaluate(name, panel, trunk, stats, generators, heads, files, common_bytes, rank):
    nm = wavelengths(name)
    x = standardize(pixels(panel), P["data"][name], stats)
    y = torch.from_numpy(panel.labels)
    native = generators["native"]
    record = dict(sites=panel.facts(), nm=nm, methods={})
    paired = {}
    for m in METHODS:
        gen = generators[m]
        k = gen(nm)
        f, sec = features(trunk, x, k)
        if m == "native":
            ref = f
        assert torch.isfinite(f).all()
        rows, preds, correct = {}, {}, []
        for seed, head in heads.items():
            s = scores(f, head)
            a = metrics(s, y)
            predictions = s.argmax(1)
            native_cls = scores(ref, head).argmax(1)
            a["agreement"] = float((predictions == native_cls).double().mean())
            rows[seed] = a
            preds[seed] = s
            correct.append((predictions == y).numpy())
        paired[m] = np.stack(correct)
        saved = dump(WORK / f"{name}-{m}.st", {"features": f, "labels": y, **preds}, panel=name)
        gen_mac = macs(m, rank, len(nm))
        row = dict(seeds=rows, kernel=kernel_stats(gen, native, nm), feature_relative=relative(f, ref),
                   total_bytes=common_bytes+files[m]["bytes"], scratch_kernel_and_bias_bytes=sum(
                       v.numel()*v.element_size() for v in k), generator_mac=gen_mac,
                   mac_per_batch16=gen_mac+16*trunk_macs(len(nm)), feature_wall_s=sec,
                   feature_file=saved)
        record["methods"][m] = row
        print(name, m, "feature sweep complete", flush=True)
    if not np.array_equal(paired["compiled"], paired["native"]):
        raise RuntimeError("compiled catalog must reproduce native predictions")
    record["bootstrap_mirror_minus"] = bootstrap(paired, panel.cells, 107920+int(name == "B"))
    gc.collect()
    record["timing"], record["order"] = timed(trunk, generators, x[:16], nm, next(iter(heads.values())),
                                                107930+int(name == "B"))
    print(name, "paired clocks complete", flush=True)
    return record


@torch.inference_mode()
def main():
    start = perf_counter()
    freeze = frozen()
    dev = get(RUNS / "DEVELOPMENT.json")
    chosen = freeze["selected"]
    assert chosen == dev["selected"]
    def paid(row):
        path = check(WORK / row["file"], row["sha256"])
        assert path.stat().st_size == row["bytes"]
        return path
    trunk, stats, spec = load_trunk(paid(dev["trunk"]))
    files = {"native": dev["generator"], **dev["compressed"]}
    generators = {k: Generator(paid(v)) for k, v in files.items()}
    open_audit()
    selected = panels(test=True)
    for split in ("train", "val"):
        assert selected[split].facts()["digest"] == dev["splits"][split]["digest"]
        assert selected[split].classes == spec["classes"]
    lists = {k: wavelengths(k) for k in ("A", "B")}
    files["compiled"], offline = compile_catalog(WORK, generators["native"], lists)
    generators["compiled"] = Generator(paid(files["compiled"]))
    assert set(generators) == set(METHODS)
    heads = export_heads(dev, chosen["alpha"], WORK)
    readouts = {k: read(paid(v))[0] for k, v in heads.items()}
    sizes = {row["bytes"] for row in heads.values()}
    assert len(sizes) == 1
    fixed = dev["trunk"]["bytes"] + sizes.pop()
    result = dict(experiment_id=P["experiment_id"], freeze=get(RUNS / "AUDIT_OPENED.json"),
                  chosen=chosen, trunk=dev["trunk"], heads=heads, generators=files,
                  offline_catalog_s=offline, panels={})
    for k in lists:
        record = evaluate(k, selected[k], trunk, stats, generators, readouts, files, fixed, chosen["rank"])
        result["panels"][k] = record
        write(WORK / ("panel-" + k + ".json"), record)
    result["audit_wall_s"] = perf_counter()-start
    verdict = decision(result)
    write(RUNS / "AUDIT.json", result)
    write(RUNS / "DECISION.json", verdict)
    table(result, verdict)
    print(verdict["decision"], verdict["gates"], flush=True)


if __name__ == "__main__":
    setup()
    main()
