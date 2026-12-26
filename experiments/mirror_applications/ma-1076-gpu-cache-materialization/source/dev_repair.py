"""One-off verification of the development checkpoint callback repair."""
import json

from cohorts import CACHE, P, PANELS, ROOT, sha, save


if __name__ == "__main__":
    assert not (ROOT / "FREEZE.json").exists()
    blocks = []
    for w in PANELS:
        for seed in P["development"]["worlds_or_seeds"]:
            folder = f'dev_{w["name"]}_{seed}'
            new = CACHE / folder
            old = CACHE / "development_before_sha_fix" / folder
            a, b = [json.loads((path / "baselines.json").read_text()) for path in (old, new)]
            assert a["parts"] == b["parts"] and a["methods"].keys() == b["methods"].keys()
            checks = 0
            for k, v in a["methods"].items():
                for ep, hist in v["hist"].items():
                    recent = b["methods"][k]["hist"][ep]
                    assert all(recent[key] == value for key, value in hist.items() if key != "seconds")
                    if k == "dhe":
                        assert sha(old / f"{ep}.bin") == recent["sha256"] == sha(new / f"{ep}.bin")
                    checks += 1
            blocks.append(dict(panel=w["name"], seed=seed, epochs_equal=checks, dhe_files_equal=4,
                               before_sha256=sha(old / "baselines.json"), after_sha256=sha(new / "baselines.json")))
    save(ROOT / "runs/development_callback_check.json", dict(audit_opened=False, checks=blocks))
    print("epoch records", sum(r["epochs_equal"] for r in blocks), "DHE files", 4 * len(blocks))
