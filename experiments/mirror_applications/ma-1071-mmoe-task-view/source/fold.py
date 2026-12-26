"""Serving-only affine reparameterizations of the five frozen Mirror gates."""
import hashlib
import json
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import CACHE, sha
from model import Restaurant, SCHEMA, decode, encode, paired
import run

DESCRIPTION = {**SCHEMA,"factors":"gate includes task rotation and centering, no further centering."
               " regional rotates shifted pairs, expanded selects one of three region gates per objective"}


def rotation(a,shifted=False):
    # Basis rows are column inputs transposed. Transform then transpose back.
    eye = torch.eye(6)
    raw = eye.roll(-1,-1) if shifted else eye
    out = paired(raw,a,True)
    return (out.roll(1,-1) if shifted else out).T.contiguous()


class Folded(Restaurant):
    def __init__(self,method,items):
        assert method in ("regional","expanded")
        super().__init__("native",items)
        self.method = method
        if method=="regional":
            self.code = nn.Parameter(torch.zeros(3,3))
        else:
            self.gw = nn.Parameter(torch.zeros(3,3,6,16))
            self.gb = nn.Parameter(torch.zeros(3,3,6))

    def forward(self,x,inspect=False):
        u = x[:,0].long()-1001
        p = torch.searchsorted(self.keys,x[:,1].contiguous())
        r = x[:,2:5].argmax(1)
        z = torch.cat((self.users[0,u],self.places[0,p],x[:,2:].float()),dim=1)
        h = F.linear(z,self.w[0],self.b[0]).view(len(x),6,8).relu()
        raw = F.linear(z,self.gw.reshape(-1,16),self.gb.flatten())
        if self.method=="regional":
            logits = paired(raw.view(-1,3,6).roll(-1,-1), self.code[r,None],True).roll(1,-1)
        else:
            logits = raw.view(-1,3,3,6)[torch.arange(len(x)),r]
        g = logits.softmax(-1)
        mix = torch.bmm(g,h)
        hidden = (torch.bmm(mix.transpose(0,1),self.tw.transpose(1,2)) + self.tb[:,None,:]).relu()
        out = (torch.bmm(hidden,self.out.transpose(1,2)) + self.offset[:,None,:]).squeeze(-1).T
        return (out,g) if inspect else out


@torch.no_grad()
def fold(src,method):
    assert src.method=="mirror"
    other = Folded(method,src.keys)
    for name,val in other.named_parameters():
        if name not in {"gw","gb","code"}:
            val.copy_(getattr(src,name))
    center = torch.eye(6) - torch.ones(6,6)/6
    a = torch.stack([rotation(c) @ center for c in src.code[0]])
    rows = a @ torch.cat((src.gw,src.gb[...,None]),dim=2)
    if method == "regional":
        other.code.copy_(src.code[1])
    else:
        b = torch.stack([rotation(c,True) for c in src.code[1]])
        rows = b[:,None] @ rows[None]
    other.gw.copy_(rows[...,:16])
    other.gb.copy_(rows[...,16])
    return other.eval()


def write(m):
    blob = encode(m)
    n, = struct.unpack("<I",blob[:4])
    header = json.loads(blob[4:n+4])
    raw = json.dumps(dict(header,**DESCRIPTION),sort_keys=True,separators=(",",":")).encode()
    return struct.pack("<I",len(raw))+raw+blob[n+4:]


def restore(raw):
    n, = struct.unpack("<I",raw[:4])
    header = json.loads(raw[4:4+n])
    state = {}
    pos = n+4
    for key,shape,dtype in header["layout"]:
        assert dtype in ("<i4","<f4")
        k = int(np.prod(shape))
        state[key] = torch.from_numpy(np.frombuffer(raw,dtype,count=k,offset=pos).copy().reshape(shape))
        pos += 4*k
    out = Folded(header["method"],state["keys"])
    out.load_state_dict(state,strict=True)
    assert write(out)==raw
    return out.eval()


@torch.inference_mode()
def interleave(models,x):
    batch = x[torch.arange(256)%len(x)]
    names = list(models)
    durations = {k:[] for k in names}
    for step in range(120):
        i = step % len(names)
        for k in names[i:] + names[:i]:
            t = time.perf_counter_ns()
            models[k](batch)
            ms = (time.perf_counter_ns()-t)/1.e6
            if step>=20:
                durations[k].append(ms)
    return {k:dict(qps=float(256000/np.mean(t)),p50_ms=float(np.median(t)),p95_ms=float(np.quantile(t,.95)))
            for k,t in durations.items()}


@torch.no_grad()
def evaluate():
    frozen = run.check_freeze()
    audit = json.loads(run.AUDIT.read_text())
    test = run.read("audit",frozen=True)
    results = []
    for seed in frozen["seeds"]:
        models, details = {}, {}
        for name in ("native","mirror"):
            rec = next(r for r in audit["records"] if r["seed"]==seed and r["method"]==name)
            path = CACHE/"paid"/f"{seed}_{name}.bin"
            assert sha(path)==rec["sha256"]
            models[name] = decode(path.read_bytes())
            details[name] = dict(bytes=rec["bytes"],macs=rec["cost"]["dense_macs"])
        ref = models["mirror"]
        z,g = ref(test.x,inspect=True)
        for m in ("regional","expanded"):
            binary = write(fold(ref,m))
            model = restore(binary)
            q,h = model(test.x,inspect=True)
            models[m] = model
            dz,dg = float((z-q).abs().max()),float((g-h).abs().max())
            assert max(dz,dg)<1.e-5
            details[m] = dict(bytes=len(binary),serialized_sha256=hashlib.sha256(binary).hexdigest(),
                              max_logit_delta=dz,max_gate_delta=dg,macs=1416 if m=="regional" else 1992,
                              tensor_delta_bytes=sum(t.nbytes for t in model.state_dict().values()) -
                                                 sum(t.nbytes for t in ref.state_dict().values()))
        results.append(dict(seed=seed,models=details,timing=interleave(models,test.x)))
    doc = dict(post_hoc=True,training=False,audit_sha256=sha(run.AUDIT),passed=True,
               batch=256,warmups=20,repeats=100,results=results)
    run.save(run.RUNS/"folded.json",doc)
    for k in details:
        print(k,details[k],np.mean([r["timing"][k]["qps"] for r in results]))
    for k in ("regional","expanded"):
        print(k,max(r["models"][k]["max_logit_delta"] for r in results),
              max(r["models"][k]["max_gate_delta"] for r in results))


if __name__=="__main__":
    run.init()
    evaluate()
