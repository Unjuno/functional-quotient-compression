"""Unknown-user policies for a fixed DHE predictor. The item code is independent."""
import sys
from pathlib import Path
import struct
import json

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
SHARED=ROOT.parent
sys.path.insert(0,str(SHARED/"source"))

from model import encode,decode,lookup,transformed
from data import CACHE,sha

P=json.loads((ROOT/"PROTOCOL.json").read_text())
POLICIES=("lookup","packed","zero","global","weighted")
FORMAT={"codec":"AM03 LE","content":"original model bytes, optional training mean f32x16, membership",
        "bits":"little-endian bit order. known iff cohort and bit(user//mod) set within size.",
        "lookup":"sorted int32. unknown goes to mean unless zero. global ignores all user IDs."}


class Fallback(nn.Module):
    def __init__(self,base,policy,mu,index,remainder):
        super().__init__()
        self.original=base
        self.policy=policy
        self.remainder=remainder
        assert policy in POLICIES
        assert mu.dtype==torch.float32 and len(mu)==(0 if policy=="zero" else 16)
        assert index.dtype==(torch.int32 if policy=="lookup" else torch.uint8)
        assert len(index)>0 or policy=="global"
        self.register_buffer("mean",mu.clone())
        self.register_buffer("index",index.clone())

    def known(self,user):
        if self.policy=="lookup":
            return lookup(self.index,user)[1]
        assert self.policy!="global"
        slot=user.long()//12
        idx=slot//8
        valid=(user%12==self.remainder)&(idx>=0)&(idx<len(self.index))
        bits=self.index[idx.clamp(0,len(self.index)-1)].long()
        return valid & (((bits>>(slot%8))&1)==1)

    def forward(self,x):
        m=self.original
        b=m if m.method=="dhe" else m.base
        if self.policy=="global":
            u,i=self.mean.expand(len(x),-1),b.decoder(x[:,1]+400000)
        else:
            u,i=b.embed(x)
            mask=self.known(x[:,0])
            u=torch.where(mask[:,None],u,0. if self.policy=="zero" else self.mean)
        if m.method=="dhe":
            return m.head(u*i).flatten()
        ix,active=lookup(m.keys,x[:,1])
        if m.method=="bias":
            return b.head(u*i).flatten()+m.code[ix,0]*active
        vec=torch.where(active[:,None],transformed(i,m.code[ix],m.method),i)
        return b.head(u*vec).flatten()


@torch.no_grad()
def build(m,train,policy,remainder):
    assert m.method in ("dhe","bias","gain","rotate")
    base=m if m.method=="dhe" else m.base
    ids,weight=torch.unique(train.x[:,0],sorted=True,return_counts=True)
    assert bool((ids%12==remainder).all())
    if policy=="zero":
        mu=torch.empty(0)
    else:
        v=base.decoder(ids)
        if policy=="weighted":
            mu=(v*weight[:,None]).sum(0)/weight.sum()
        else:
            mu=v.mean(0)
    if policy=="lookup":
        index=ids
    elif policy=="global":
        index=torch.empty(0,dtype=torch.uint8)
        remainder=0
    else:
        bucket=ids.numpy()//12
        bits=np.zeros(bucket[-1]+1,dtype=np.uint8)
        bits[bucket]=1
        index=torch.from_numpy(np.packbits(bits,bitorder="little"))
    return Fallback(m,policy,mu,index,remainder).eval()


def write(model):
    if not isinstance(model,Fallback):
        return encode(model)
    raw=encode(model.original)
    meta=dict(FORMAT,policy=model.policy,inner=len(raw),mod=12,remainder=model.remainder,
              mean=len(model.mean),entries=len(model.index))
    header=json.dumps(meta,separators=(",",":"),sort_keys=True).encode()
    idx=model.index.numpy().astype("<i4" if model.policy=="lookup" else "u1",copy=False)
    return struct.pack("<I",len(header))+header+raw+model.mean.numpy().astype("<f4").tobytes()+idx.tobytes()


def read(blob):
    n,=struct.unpack("<I",blob[:4])
    h=json.loads(blob[4:4+n])
    if h.get("codec")!=FORMAT["codec"]:
        return decode(blob)
    end=4+n+h["inner"]
    m=decode(blob[4+n:end])
    mu=torch.from_numpy(np.frombuffer(blob,"<f4",count=h["mean"],offset=end).copy())
    dt="<i4" if h["policy"]=="lookup" else "u1"
    ix=torch.from_numpy(np.frombuffer(blob,dt,count=h["entries"],offset=end+mu.nbytes).copy())
    result=Fallback(m,h["policy"],mu,ix,h["remainder"]).eval()
    assert write(result)==blob
    return result
