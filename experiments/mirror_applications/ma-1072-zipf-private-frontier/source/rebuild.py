"""Recover missing CPU audit artifacts from the frozen training configuration."""
import hashlib
import json

from data import CACHE,WORLDS,load,prepare
from fit import base_fit,embed_train,private_fit,select_rows
from metrics import group
from model import encode,decode
import run


def check_or_save(record, model, path):
    raw=encode(model)
    assert hashlib.sha256(raw).hexdigest()==record["sha256"] and len(raw)==record["bytes"]
    if path.exists():
        assert raw==path.read_bytes()
    else:
        path.write_bytes(raw)


def rebuild():
    config=run.check_freeze()
    prepare(fresh=True)
    index=group(json.loads(run.AUDIT.read_text())["records"])
    for w in WORLDS:
        train=load(w,"train")
        keys,_=run.conditions(train,w)
        for seed in config["seeds"]:
            panel=w["name"]
            rows=index[panel,seed]
            out=CACHE/"paid"/f"{panel}_{seed}"
            out.mkdir(parents=True,exist_ok=True,mode=0o700)
            for method,ep in config["epochs"].items():
                model,info=base_fit(method,seed,train,ep)
                check_or_save(rows[method],model,out/(method+".bin"))
                if method=="dhe":
                    shared=model
            embeddings=embed_train(shared,train)
            selected={key:select_rows(train,value) for key,value in keys.items()}
            for name,r in rows.items():
                if r["private"] is None:
                    continue
                at=(r["allocation"],r["budget"])
                model,info=private_fit(shared,r["method"],keys[at],train,embeddings,selected[at],seed)
                check_or_save(r,model,out/(name+".bin"))
            print(panel,seed,len(rows),"retrained and checked",flush=True)


if __name__=="__main__":
    run.init()
    rebuild()
