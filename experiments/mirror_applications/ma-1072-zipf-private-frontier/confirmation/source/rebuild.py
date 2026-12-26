"""Recreate the 90 audited payloads from the hash-pinned training records."""
import hashlib
import json

import trial
import panel
from fallback import P,write
from metrics import group
import run


def rebuild():
    frozen=panel.check()
    doc=json.loads(panel.AUDIT.read_text())
    assert trial.sha(panel.FREEZE)==doc["freeze_sha256"]
    panel.prepare()
    index=group(doc["records"])
    for w in P["panels"]:
        train=panel.load(w,"train")
        for seed in frozen["seeds"]:
            models,_=trial.models(w,seed,train)
            key=w["name"],seed
            out=panel.DIR/f"{key[0]}_{seed}"
            out.mkdir(exist_ok=True,mode=0o700)
            assert set(models)==set(index[key])
            for name,m in models.items():
                blob=write(m)
                item=index[key][name]
                assert len(blob)==item["bytes"]
                assert hashlib.sha256(blob).hexdigest()==item["sha256"]
                path=out/(name+".bin")
                if path.exists():
                    assert blob==path.read_bytes()
                else:
                    path.write_bytes(blob)
            print(*key,len(models),"recreated and checked",flush=True)


if __name__=="__main__":
    run.init()
    rebuild()
