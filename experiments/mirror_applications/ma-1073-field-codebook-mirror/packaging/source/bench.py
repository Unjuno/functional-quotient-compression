"""Build 4 paired deployments per AM-01 model. Time all in each panel/seed together."""
from collections import defaultdict
import hashlib
import json
import platform
import subprocess
import time

import torch
import numpy as np

from pack import THIS, TARGET, CPP, MODES, KEYS, Server, pack, check_index, split, compiled
from panels import CACHE, AUDIT, FREEZE, PANELS, init, dataset, frozen, save, sha, environment, prepare
from model import lookup

RUN = THIS / "runs" / "benchmark.json"
PROTOCOL = THIS / "PROTOCOL.json"


def hashes():
    return {str(k.relative_to(THIS)): sha(k) for k in
            (PROTOCOL, CPP, THIS / "source/pack.py", THIS / "source/bench.py")}


def load_keys(m):
    return {k: v.detach().numpy() for k, v in m.state_dict().items() if k in KEYS}


def checks(server, keys):
    if server.direct:
        assert set(server.index) == set(keys)
        return sum(check_index(d, keys[k]) for k, d in server.index.items())
    original = load_keys(server.model)
    assert set(original) == set(keys)
    n = 0
    for k, x in keys.items():
        assert np.array_equal(original[k], x)
        probes = np.unique(np.concatenate((x, x - 1, x + 1,
                                           np.array([-2147483648, -1, 0, 2147483647], dtype="<i4"))))
        pos, ok = lookup(torch.from_numpy(original[k]), torch.from_numpy(probes))
        mask = np.isin(probes, x)
        assert np.array_equal(ok.numpy(), mask)
        assert np.array_equal(pos.numpy()[mask], np.searchsorted(x, probes[mask]))
        n += len(probes)
    return n


def encode_row(item, mode, output_dir, original):
    raw = pack(original, mode)
    path = output_dir / (item["name"] + "." + mode + ".bin")
    if path.exists():
        assert raw == path.read_bytes()
    else:
        path.write_bytes(raw)
    assert path.stat().st_size == len(raw)
    server = Server(path.read_bytes(), original)
    h, _ = split(raw)
    no_stride = pack(original, mode, normalize=False)
    row = dict(panel=item["panel"], seed=item["seed"], method=item["name"], mode=mode,
               source_sha256=item["sha256"], sha256=sha(path), bytes=path.stat().st_size,
               header_bytes=server.header, index_bytes=server.index_storage,
               tensor_bytes=server.resident, resident_index=server.index_resident,
               bytes_without_stride=len(no_stride),
               gcd=[m["step"] for m in h.get("index", {}).get("fields", {}).values()])
    return row, server


@torch.inference_mode()
def timing(servers, test, seed):
    batch = test.x[(torch.arange(512) + seed * 127) % len(test)]
    times = defaultdict(list)
    # Cycle method order and format order independently. One forward per cell per pass.
    names = list(dict.fromkeys(n for n, mode in servers))
    for turn in range(56):
        offset = (turn + seed) % len(names)
        for j, name in enumerate(names[offset:] + names[:offset]):
            k = (j + seed + turn // 4) % len(MODES)
            for mode in MODES[k:] + MODES[:k]:
                model = servers[name, mode]
                start = time.perf_counter_ns()
                model(batch)
                elapsed = time.perf_counter_ns() - start
                if turn >= 8:
                    times[name, mode].append(elapsed)
    return times


@torch.inference_mode()
def block(panel, seed, sample, rows):
    name = f"{panel}_{seed}"
    out = TARGET / name
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    servers, data = {}, []
    for item in rows:
        method = item["name"]
        original_path = CACHE / "paid" / name / (method + ".bin")
        if not original_path.exists():
            original_path = CACHE / "reconstructed" / name / (method + ".bin")
        assert sha(original_path) == item["sha256"]
        original = original_path.read_bytes()
        for mode in MODES:
            rec, server = encode_row(item, mode, out, original)
            if mode == "native":
                keys = load_keys(server.model)
            rec["rank_probes"] = checks(server, keys)
            z = torch.cat([server(t) for t in sample.x.split(4096)])
            assert z.isfinite().all()
            rec["logit_sha256"] = hashlib.sha256(z.numpy().astype("<f4").tobytes()).hexdigest()
            assert rec["logit_sha256"] == item["logit_sha256"]
            servers[method, mode] = server
            data.append(rec)
    assert len(servers) == len(data) == 38 * 4
    measurements = timing(servers, sample, seed)
    for r in data:
        r["ns"] = measurements[r["method"], r["mode"]]
        assert len(r["ns"]) == 48 and min(r["ns"]) > 0
    return data


if __name__ == "__main__":
    init()
    assert not RUN.exists()
    compiled()
    f = frozen()
    prepare(audit=True)
    a = json.loads(AUDIT.read_text())
    assert a["freeze_sha256"] == sha(FREEZE)
    script = hashes()
    results = []
    start = time.perf_counter()
    for w in PANELS:
        panel = w["name"]
        _, sample, parts = dataset(w, "audit")
        assert parts == a["parts"][panel]
        for seed in f["seeds"]:
            rows = [r for r in a["records"] + a["folded"] if (r["panel"], r["seed"]) == (panel, seed)]
            records = block(panel, seed, sample, rows)
            save(TARGET / f"{panel}_{seed}" / "timing.json", records)
            results.extend(records)
            print(panel, seed, len(records), round(time.perf_counter() - start, 2), flush=True)
    assert script == hashes()
    save(RUN, dict(experiment_id="MA-1073", amendment="AM-02", protocol_sha256=sha(PROTOCOL),
                   files=script, source_audit_sha256=sha(AUDIT), records=results,
                   environment=dict(**environment(), arch=platform.machine(),
                                    compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]),
                   wall_s=time.perf_counter() - start))
