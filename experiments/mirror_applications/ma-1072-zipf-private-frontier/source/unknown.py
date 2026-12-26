"""Post hoc, fully paid membership and cold user mean intervention."""
import hashlib
import json
import struct
import time

import numpy as np
import torch
from torch import nn

from data import ROOT,CACHE,WORLDS,sha,load
from model import decode,encode,lookup,transformed,cost
from fit import predict
from metrics import group,quality,slices
from supplement import interleave
import run

SCHEMA=dict(version="ma1072-cold-v1",policy="sorted int32 users, unknowns get mean of unique train users",
            mean="16 FP32 LE",layout="header size, json, inner payload, ascending int32 keys, mean")


class Cold(nn.Module):
    def __init__(self,original,keys,average):
        super().__init__()
        self.original=original
        self.register_buffer("keys",keys.clone())
        self.register_buffer("average",average.clone())

    def forward(self,x):
        m=self.original
        base=m if m.method=="dhe" else m.base
        u,i=base.embed(x)
        _,known=lookup(self.keys,x[:,0])
        u=torch.where(known[:,None],u,self.average)
        if m.method=="dhe":
            return m.head(u*i).flatten()
        ix,active=lookup(m.keys,x[:,1])
        if m.method=="bias":
            return base.head(u*i).flatten()+m.code[ix,0]*active
        assert m.method=="rotate"
        v=torch.where(active[:,None],transformed(i,m.code[ix],m.method),i)
        return base.head(u*v).flatten()


def write(model):
    inner=encode(model.original)
    header=json.dumps(dict(SCHEMA,inner_bytes=len(inner),users=len(model.keys)),
                      sort_keys=True,separators=(",",":")).encode()
    ids=model.keys.numpy().astype("<i4",copy=False).tobytes()
    avg=model.average.numpy().astype("<f4",copy=False).tobytes()
    return struct.pack("<I",len(header))+header+inner+ids+avg


def restore(raw):
    n,=struct.unpack("<I",raw[:4])
    meta=json.loads(raw[4:4+n])
    offset=n+4
    end=offset+meta["inner_bytes"]
    inner=decode(raw[offset:end])
    keys=torch.from_numpy(np.frombuffer(raw,"<i4",count=meta["users"],offset=end).copy())
    assert bool((keys[1:]>keys[:-1]).all())
    mean=torch.from_numpy(np.frombuffer(raw,"<f4",count=16,offset=end+4*len(keys)).copy())
    model=Cold(inner,keys,mean).eval()
    assert write(model)==raw
    return model


@torch.no_grad()
def augment(m,train):
    base=m if m.method=="dhe" else m.base
    keys=torch.unique(train.x[:,0],sorted=True)
    avg=base.decoder(keys).mean(0)
    return Cold(m,keys,avg).eval()


def evaluate():
    frozen=run.check_freeze()
    assert frozen["selection"]["name"]=="rotate.tail5.2048"
    audit=json.loads(run.AUDIT.read_text())
    idx=group(audit["records"])
    rows=[]
    for w in WORLDS:
        panel=w["name"]
        train,test=load(w,"train"),load(w,"audit")
        masks=slices(train,test)
        masks["unknown_user"]=~masks["known_user"]
        for seed in frozen["seeds"]:
            for name in ("dhe","rotate.tail5.2048","bias.tail5.2048","full","prior"):
                row=idx[panel,seed][name]
                path=CACHE/"paid"/f"{panel}_{seed}"/(name+".bin")
                assert sha(path)==row["sha256"]
                orig=decode(path.read_bytes())
                z=predict(orig,test)
                assert hashlib.sha256(z.numpy().astype("<f4",copy=False).tobytes()).hexdigest()==row["logit_sha256"]
                item_keys=orig.keys if name.startswith(("rotate","bias")) else None
                metrics=quality(test,z,masks,item_keys)
                assert all(metrics[k]==v for k,v in row["metrics"].items())
                result=dict(panel=panel,seed=seed,name=name,original=metrics,base_bytes=row["bytes"])
                if name not in ("full","prior"):
                    start=time.perf_counter()
                    raw=write(augment(orig,train))
                    export_ms=1000*(time.perf_counter()-start)
                    adjusted=restore(raw)
                    y=predict(adjusted,test)
                    assert torch.equal(z[masks["known_user"]],y[masks["known_user"]])
                    result.update(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                                  export_ms=export_ms,export_users=len(adjusted.keys),
                                  known_logits_identical=True,roundtrip_exact=True,
                                  adjusted=quality(test,y,masks,item_keys),
                                  dense_macs=cost(orig.method)["macs"],
                                  time=interleave(orig,adjusted,test,seed))
                rows.append(result)
    run.save(run.RUNS/"unknown_users.json",dict(post_hoc=True,decision_unchanged=True,
                  audit_sha256=sha(run.AUDIT),plan_sha256=sha(ROOT/"COLD_USER_DIAGNOSTIC.md"),
                  timing="original vs replacement user fallback in interleaved blocks",records=rows))
    print("post hoc models checked",sum("adjusted" in r for r in rows))


if __name__=="__main__":
    run.init()
    evaluate()
