"""Post-lock storage-only crossover for a finite menu of three-band spectra."""

from itertools import combinations
from tempfile import TemporaryDirectory
from pathlib import Path
import torch

from settings import RUN, HERE, DEST, SENSORS, get, write, read, check, setup, digest, require_audit
from spectral import Stem, packgen, nm_for


@torch.inference_mode()
def measure():
    require_audit()
    dev = get(RUN / "DEVELOPMENT.json")
    saved = dev["models"]
    head = dev["heads"]["native"]["108021"]
    shared = sum(check(DEST / r["file"], r["sha256"]).stat().st_size for r in [head, saved["trunk"]])
    row = saved["gens"]["native"]
    native = Stem(check(DEST / row["file"], row["sha256"]), SENSORS)
    options = [(sensor, nm_for(sensor, ctx)) for ctx in ["test", "fit"] for sensor in SENSORS]
    for sensor, spec in SENSORS.items():
        for subset in combinations(spec["nm"], 3):
            if (sensor, list(subset)) not in options:
                options.append((sensor, list(subset)))
    assert len(options) == 8
    out = []
    with TemporaryDirectory(dir=DEST) as tmp:
        atoms, catalog = {}, {}
        for i, (k, nm) in enumerate(options, start=1):
            dispatch = k if i <= 2 else k + str(i)
            layout = {k: dict(SENSORS[k], additional=[SENSORS[k]["nm"].index(b) for b in nm])}
            native.layout = layout
            w, b = native(k, "additional")
            atoms[dispatch + ".w"] = w
            atoms[dispatch + ".b"] = b
            catalog[dispatch] = nm
            path = Path(tmp) / f"catalog{i}.st"
            rec = packgen(path, "compiled", atoms, catalog=catalog)
            tensors, meta = read(path)
            assert meta["catalog"] == catalog
            assert all(torch.equal(tensors[item], atoms[item]) for item in atoms)
            if i == 2:
                assert rec["sha256"] == saved["gens"]["compiled"]["sha256"]
            out.append(
                {
                    **rec,
                    "lists": i,
                    "added_sensor": k,
                    "added_nm": nm,
                    "catalog_total_bytes": shared + rec["bytes"],
                    "paired_scope": "two held lists" if i == 2 else "storage only",
                }
            )
    costs = {}
    for tag in ["native", "rank8", "mirror", "gate", "free"]:
        r = saved["gens"][tag]
        exact = check(DEST / r["file"], r["sha256"]).stat().st_size
        costs[tag] = dict(
            stem_bytes=exact,
            total_bytes=shared + exact,
            first_smaller_than_catalog=next(
                (item["lists"] for item in out if item["bytes"] > exact), None
            ),
        )
    write(
        HERE / "reporting" / "CATALOG.json",
        dict(
            experiment_id="MA-1080",
            source_sha256=digest(Path(__file__)),
            scope="Descriptive cost only",
            model="One exact FP32 filter and bias per sensor-list, stored with full list dispatch. "
            "The shared trunk includes instrument wavelengths and layout, one shared head. "
            "Two lists repeat the audited static comparator byte for byte. All other counts "
            "describe storage with no predictions. No precision change, entropy coding, or "
            "deduplication of subcomponents. Dynamic bundle length says nothing about fidelity.",
            rows=out,
            dynamic=costs,
            roundtrip_tensors_exact=True,
            head_and_trunk_bytes=shared,
        ),
    )
    print([r["bytes"] for r in out], costs["mirror"])


if __name__ == "__main__":
    setup()
    measure()
