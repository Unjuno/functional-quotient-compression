"""Check descriptive diagnostics without altering or reselection of the primary run."""
import json
import math
from statistics import mean

from inputs import sha
from model import METHODS, MMoE, payload
from private import Partial
import diagnostics
import run


def validate():
    frozen = run.check_freeze()
    def read(name):
        return json.loads((run.RUNS / (name + ".json")).read_text())
    audit, dev = read("audit"), read("development")
    diag, folded, partial = read("diagnostics"), read("folded"), read("private_development")
    assert diag["audit_sha256"] == folded["audit_sha256"] == sha(run.AUDIT)
    assert diag["independent_decision"] is False and folded["post_hoc"]
    assert partial["post_hoc"] and partial["development_only"] and partial["endpoint_hashes_match"]
    records = audit["records"]
    for seed in frozen["fresh_seeds"] + ["mean"]:
        rows = records if seed == "mean" else [r for r in records if r["seed"] == seed]
        assert diagnostics.fronts(rows) == diag["dominators"][str(seed)]
    for control in set(METHODS) - {"mirror"}:
        for task in run.TARGETS:
            def average(m):
                return mean(r["metrics"][task]["auc"] for r in records if r["method"] == m)
            estimate = diag["mirror_minus_control"][control][task]
            assert abs(average("mirror") - average(control) - estimate["delta"]) < 1e-12
            assert math.isfinite(estimate["se"]) and estimate["se"] >= 0
            for sign, bound in zip((-1,1), estimate["normal_95"]):
                assert abs(estimate["delta"] + sign * 1.96 * estimate["se"] - bound) < 1e-12
    assert [row["seed"] for row in folded["results"]] == frozen["fresh_seeds"]
    for row in folded["results"]:
        assert row["max_logit_error"] <= .0001 and row["passed"]
        assert row["eager_bytes"] == len(payload(MMoE("mirror")))
        assert row["resident_cache_extra_bytes"] == 2 * 6 * 32 * 25 * 4
        assert row["serialized_bytes"] > row["eager_bytes"]
        assert len(row["serialized_sha256"]) == 64
        for timing in row["timing"].values():
            assert timing["qps"] > 0 and timing["p95_ms"] >= timing["p50_ms"] > 0
    assert [row["seed"] for row in partial["results"]] == run.P["development"]["seeds"]
    for row in partial["results"]:
        group = row["methods"]
        assert set(group) == {"native", "private", "encoder_only", "expert_only"}
        for method, record in group.items():
            ref = method in ("native", "private")
            net = MMoE(method) if ref else Partial(method)
            assert len(payload(net)) == record["bytes"] and record["roundtrip_exact"]
            assert record["updates"] == 3 * math.ceil(dev["train"]["rows"] / run.BATCH)
            assert record["examples"] == 3 * dev["train"]["rows"]
            if ref:
                saved = next(r for r in dev["records"] if r["seed"] == row["seed"] and r["method"] == method)
                assert saved["payload_sha256"] == record["payload_sha256"]
                assert saved["history"][2]["metrics"] == record["metrics"]
        for task in run.TARGETS:
            value = {m:r["metrics"][task]["auc"] for m,r in group.items()}
            assert abs(row["auc_interaction"][task] - (value["native"] + value["private"]
                       - value["encoder_only"] - value["expert_only"])) < 1e-12
    result = dict(experiment_id="MA-1070", post_hoc=True, primary_gate_unchanged=True,
                  input_sha256={p.name:sha(p) for p in sorted(run.RUNS.glob("*.json"))},
                  development_endpoint_hash_matches=2 * len(partial["results"]),
                  folds_checked=len(folded["results"]), private_comparisons_checked=len(partial["results"]),
                  checks="Aggregate consistency and endpoints. Fold logits and partial-model roundtrips are tested at generation.",
                  passed=True)
    run.save(run.ROOT/"SUPPLEMENT_VERIFICATION.json",result)


if __name__ == "__main__":
    validate()
