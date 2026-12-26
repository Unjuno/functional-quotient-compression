"""Validate original and rebuilt files, logs, throughput and all comparison flags."""
import argparse
import csv
import hashlib
import io
import json
import unittest

import numpy as np
import torch

from pack import THIS, MODES, KEYS, Server, pack, split, unpack, TARGET
from bench import RUN, PROTOCOL, hashes
from panels import CACHE, AUDIT, PANELS, init, dataset, frozen, sha, prepare, save
from pack_report import table_files


@torch.inference_mode()
def replay():
    frozen()
    init()
    prepare(audit=True)
    doc = json.loads(RUN.read_text())
    assert doc["source_audit_sha256"] == sha(AUDIT) and doc["files"] == hashes()
    assert doc["protocol_sha256"] == sha(PROTOCOL)
    rows = doc["records"]
    a = json.loads(AUDIT.read_text())
    base = {(r["panel"], r["seed"], r["name"]): r for r in a["records"] + a["folded"]}
    assert len(base) == 228
    expected = {(*k, mode) for k in base for mode in MODES}
    assert len(expected) == len(rows) == 912
    files = table_files()
    for key, data in files.items():
        assert (THIS / key).read_bytes() == data.encode()
    summary = list(csv.DictReader(io.StringIO(files["RESULTS_CORE.csv"])))
    max_time_error = 0.
    for r, out in zip(rows, summary, strict=True):
        assert (r["method"], r["mode"], r["panel"], str(r["seed"])) == (
            out["method"], out["mode"], out["panel"], out["seed"])
        assert len(r["ns"]) == 48 and min(r["ns"]) > 0
        qps = (512 * len(r["ns"]) * 1.e9) / sum(r["ns"])
        max_time_error = max(max_time_error, abs(qps / float(out["qps"]) - 1))
        for q, field in ((.50, "p50_ms"), (.95, "p95_ms")):
            seconds = sorted(r["ns"])
            j, x = divmod(47 * q, 1)
            t = ((1 - x) * seconds[int(j)] + x * seconds[int(j) + 1]) / 1e6
            max_time_error = max(max_time_error, abs(t / float(out[field]) - 1))
    assert max_time_error < 1e-12
    count = 0
    for w in PANELS:
        panel = w["name"]
        _, test, meta = dataset(w, "audit")
        assert meta == a["parts"][panel]
        for r in rows:
            if r["panel"] != panel:
                continue
            mode, seed, name = r["mode"], r["seed"], r["method"]
            expected.remove((panel, seed, name, mode))
            original = base[(panel, seed, name)]
            folder = f"{panel}_{seed}"
            path = TARGET / folder / (name + "." + mode + ".bin")
            ref = CACHE / "reconstructed" / folder / (name + ".bin")
            assert sha(ref) == r["source_sha256"] == original["sha256"]
            raw = pack(ref.read_bytes(), mode)
            if path.exists():
                assert raw == path.read_bytes()
            assert len(raw) == r["bytes"] and hashlib.sha256(raw).hexdigest() == r["sha256"]
            assert len(pack(ref.read_bytes(), mode, False)) == r["bytes_without_stride"]
            kind, recovered, tab = unpack(raw)
            assert kind == mode and ref.read_bytes() == recovered
            server = Server(raw, recovered)
            assert server.header == r["header_bytes"] and server.resident == r["tensor_bytes"]
            head, payload = split(raw)
            shared_bytes = sum(np.dtype(dt).itemsize * int(np.prod(shape))
                               for k, shape, dt in head["layout"] if k not in KEYS)
            assert len(payload) - shared_bytes == r["index_bytes"]
            assert shared_bytes + r["resident_index"] == r["tensor_bytes"]
            if server.direct:
                assert set(tab) == set(server.index) and not set(server.model.state_dict()) & KEYS
                for key, index in server.index.items():
                    ref_keys = index.recover()
                    # Independent sweep includes every training key and all holes in the train span.
                    probes = torch.arange(0, int(ref_keys[-1]) + 2, dtype=torch.int32)
                    pos, known = index(probes)
                    assert np.array_equal(probes[known].numpy(), ref_keys)
                    assert torch.equal(pos[known], torch.arange(len(ref_keys)))
                    count += len(probes)
            z = torch.cat([server(x) for x in test.x.split(4096)])
            assert hashlib.sha256(z.numpy().astype("<f4").tobytes()).hexdigest() == (
                r["logit_sha256"]) == original["logit_sha256"]
        print("replayed", panel, flush=True)
    assert not expected
    comparisons = list(csv.DictReader(io.StringIO(files["runs/checks.csv"])))
    keyed = {(r["panel"], r["seed"], r["mode"], r["method"]): r for r in summary}
    assert len(comparisons) == 144 and len(keyed) == 912
    for r in comparisons:
        g = (r["panel"], r["seed"], r["mode"])
        left, right = keyed[*g, r["method"]], keyed[*g, "qr_add"]
        def passes(k, eps):
            return float(left[k]) + eps >= float(right[k])
        quality = passes("auc", .005) and passes("warm", .005) and (
            float(left["loss"]) <= float(right["loss"]) + .002)
        perf = int(left["bytes"]) <= .90 * int(right["bytes"]) and float(left["qps"]) >= .8 * float(right["qps"])
        assert (r["quality"], r["performance"], r["joint"]) == tuple(map(str, [quality, perf, quality and perf]))
    tests = unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(THIS / "tests")))
    assert tests.wasSuccessful() and not tests.skipped and tests.testsRun == 4
    return dict(experiment_id="MA-1073", amendment="AM-02", decision="DESCRIPTIVE",
                tests=dict(command="python -B -m unittest discover -s packaging/tests -v",
                           passed=tests.testsRun, failed=0),
                serialization=dict(roundtrip_checked=True, byte_exact=True, files=912, direct_rank_probes=count),
                metric_replay=dict(checked=True, identical_logit_sha256=912, paired_checks=144,
                                   max_relative_timing_reduction_difference=max_time_error),
                fresh_split_integrity_checked=False, benchmark_sha256=sha(RUN),
                notes=["Re-encoding reuses AM-01 predictions. No new labels, quality test or fit.",
                       "Ranking and logits replayed. Timings reduced from recorded samples."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = replay()
    if args.write:
        save(THIS / "VERIFICATION.json", result)
    else:
        assert result == json.loads((THIS / "VERIFICATION.json").read_text())
    print(json.dumps(result, indent=2))
