"""No fresh seeds, configurations or images in this program."""
from time import perf_counter
import torch
from common import (RUNS, WORK, P, ROOT, get, check, write, wavelengths, versions, setup)
from factors import Calibrator, Generator, kernel_stats
from probe import select_probe


@torch.inference_mode()
def main():
    if (ROOT / "FREEZE.json").exists() or (RUNS / "AUDIT_OPENED.json").exists():
        raise RuntimeError("development closed")
    start = perf_counter()
    manifest = get(WORK / "native.json")
    for key in ["trunk", "generator"]:
        row = manifest[key]
        check(WORK / row["file"], row["sha256"])
    a, probes = select_probe(manifest)
    print("native validation", [(r["alpha"], r["accuracy"]) for r in probes], flush=True)
    cal = Calibrator(WORK / "native.st")
    r, ranks = cal.select(WORK / "trial.st")
    print("held development rank errors", {k: v["relative"] for k, v in ranks.items()}, flush=True)
    manifest["selection_grid"] = dict(alpha=probes, rank=ranks)
    manifest["selected"] = dict(alpha=a, rank=r)
    outputs, facts = cal.export(WORK, r)
    manifest["calibration"] = cal.facts
    manifest["compressed"] = outputs
    manifest["maps"] = facts
    val = {}
    for method, file in outputs.items():
        gen = Generator(check(WORK / file["file"], file["sha256"]))
        val[method] = kernel_stats(gen, cal.native, wavelengths("val"))
        print(method, file["bytes"], val[method]["relative"], flush=True)
    manifest.update(validation=val, wall_selection_s=perf_counter()-start, environment=versions(),
                    experiment_id=P["experiment_id"], audit_opened=False)
    write(RUNS / "DEVELOPMENT.json", manifest)


if __name__ == "__main__":
    setup()
    main()
