"""Native and pair-specific MMoE with explicit factor controls and paid input mapping."""
import json
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import P, TASKS

METHODS = tuple(P["controls"])
UPPER = ("cart9_full", "independent_full")
PRIMARY = tuple(m for m in METHODS if m not in UPPER)
SCHEMA = {
    "codec":"MMOE71/v1",
    "dtype":"little-endian fp32 with int32 item keys",
    "targets":TASKS,
    "query":"user digits -1001, place via sorted keys, 3 latitude bands (<20.5,<23,else) onehot,"
            " price and budget low=-1 high=1 else=0, equal and known, franchise=t, area=open",
    "model":"4+4 embeddings, 8 context, 6 affine 16x8 ReLU experts, softmax gates, 8x8 ReLU 8x1 towers",
    "pairs":"task first then region, ascending within task, omit diagonal in cart6 and average its same-task logits",
    "factors":"center gate logits, task adjacent pairs then region pairs shifted one, or additive bias or rank1",
}


def pairs(method):
    if method == "cart6" or method in UPPER:
        return [(t,r) for t in range(3) for r in range(3) if method != "cart6" or r != t]
    return [(t,None) for t in range(3)]


def paired(h, a, rotate):
    x, y = h[...,::2], h[...,1::2]
    if rotate:
        c, s = a.cos(), a.sin()
        out = c*x - s*y, s*x + c*y
    else:
        out = x*(1+a), y*(1+a)
    return torch.stack(out,dim=-1).flatten(-2)


def factor(logits, code, region, method, disable):
    if disable == "both":
        return logits
    h = logits - logits.mean(-1,keepdim=True)
    if disable != "task":
        h = paired(h, code[0], method == "mirror")
    if disable != "region":
        h = paired(h.roll(-1,dims=-1), code[1][region,None], method == "mirror").roll(1,dims=-1)
    return h


def copyparam(layers, names, task_ids):
    vals = []
    for task in task_ids:
        sub = layers[task]
        for name in names:
            sub = getattr(sub,name)
        vals.append(sub.detach().clone())
    return nn.Parameter(torch.stack(vals))


class Restaurant(nn.Module):
    def __init__(self, method, items):
        super().__init__()
        assert method in METHODS and items.shape == (130,) and items.dtype == torch.int32
        assert (items[1:] > items[:-1]).all()
        self.method = method
        self.register_buffer("keys",items.clone())
        self.tasks = [t for t,r in pairs(method)]
        self.private = method == "independent_full"
        # Every common component starts from the same random draw, including the towers.
        user = nn.Embedding(138,4)
        place = nn.Embedding(130,4)
        experts = nn.Linear(16,48)
        gates = [nn.Linear(16,6) for _ in range(3)]
        towers = [nn.Sequential(nn.Linear(8,8),nn.ReLU(),nn.Linear(8,1)) for _ in range(3)]
        copies = 9 if self.private else 1
        for name,init in (("users",user.weight),("places",place.weight),
                          ("w",experts.weight),("b",experts.bias)):
            self.register_parameter(name, nn.Parameter(init.detach().clone().unsqueeze(0)
                                                        .repeat(copies,*([1]*init.ndim))))
        if method != "uniform":
            self.gw = copyparam(gates,["weight"],self.tasks)
            self.gb = copyparam(gates,["bias"],self.tasks)
        for name, key, sub in (("tw","0","weight"),("tb","0","bias"),
                               ("out","2","weight"),("offset","2","bias")):
            self.register_parameter(name, copyparam(towers,[key,sub],self.tasks))
        if method in ("gain","mirror"):
            self.code = nn.Parameter(torch.zeros(2,3,3))
        elif method == "bias":
            self.code = nn.Parameter(torch.zeros(3,6))
        elif method == "rank1":
            self.u = nn.Parameter(torch.zeros(3,6))
            self.v = nn.Parameter(torch.eye(6)[:3].clone())

    def forward(self, x, disable="none", inspect=False):
        assert disable == "none" or (self.method in ("gain","mirror") and disable in ("task","region","both"))
        uid = x[:,0].long()-1001
        pid = torch.searchsorted(self.keys,x[:,1].contiguous())
        context = x[:,2:].float()
        region = x[:,2:5].argmax(1)
        batch, n = len(x), len(self.tasks)
        if self.private:
            z = torch.cat((self.users[:,uid],self.places[:,pid],context.expand(n,-1,-1)),dim=2)
            h = torch.bmm(z,self.w.transpose(1,2)) + self.b[:,None,:]
            h = h.transpose(0,1).reshape(batch,n,6,8).relu()
            gates = (torch.bmm(z,self.gw.transpose(1,2)) + self.gb[:,None,:]).transpose(0,1)
        else:
            z = torch.cat((self.users[0,uid],self.places[0,pid],context),dim=1)
            h = F.linear(z,self.w[0],self.b[0]).view(batch,6,8).relu()
            if self.method == "uniform":
                gates = z.new_zeros(batch,n,6)
            else:
                gates = F.linear(z,self.gw.flatten(0,1),self.gb.flatten()).view(batch,n,6)
        if self.method == "bias":
            gates = gates + self.code[region,None]
        elif self.method == "rank1":
            centered = gates - gates.mean(-1,keepdim=True)
            gates = gates + self.u * (centered * self.v[region,None]).sum(-1,keepdim=True)
        elif self.method in ("gain","mirror"):
            gates = factor(gates, self.code, region, self.method, disable)
        g = gates.softmax(-1)
        mix = ((g[...,None]*h).sum(2) if self.private else torch.bmm(g,h))
        hidden = (torch.bmm(mix.transpose(0,1),self.tw.transpose(1,2)) + self.tb[:,None,:]).relu()
        pred = (torch.bmm(hidden,self.out.transpose(1,2)) + self.offset[:,None,:]).squeeze(-1).T
        if n == 6:
            # Every missing cell has two actual, trained towers from its task.
            by_task = pred.reshape(batch,3,2)
            t = torch.arange(3)
            r = region[:,None]
            column = (r - (r>t).long()).clamp(0,1)
            observed = by_task.gather(2,column[:,:,None]).squeeze(-1)
            pred = torch.where(r==t,by_task.mean(-1),observed)
        elif n == 9:
            pred = pred.reshape(batch,3,3)[torch.arange(batch),:,region]
        return (pred,g) if inspect else pred


def encode(model):
    chunks, layout = [], []
    for name,t in model.state_dict().items():
        dtype = "<i4" if name=="keys" else "<f4"
        assert t.dtype == (torch.int32 if name=="keys" else torch.float32)
        layout.append([name,list(t.shape),dtype])
        chunks.append(t.detach().numpy().astype(dtype,copy=False).tobytes())
    header = json.dumps(dict(SCHEMA, method=model.method, layout=layout),
                        separators=(",",":"),sort_keys=True).encode()
    return struct.pack("<I",len(header)) + header + b"".join(chunks)


def decode(blob):
    n, = struct.unpack("<I",blob[:4])
    header = json.loads(blob[4:4+n])
    assert all(header[k]==v for k,v in SCHEMA.items())
    state, pos = {}, 4+n
    for name,shape,dtype in header["layout"]:
        assert dtype in ("<i4","<f4")
        count = int(np.prod(shape))
        state[name] = torch.from_numpy(np.frombuffer(blob, dtype, count=count, offset=pos)
                                       .copy().reshape(shape))
        pos += 4*count
    assert pos == len(blob)
    m = Restaurant(header["method"],state["keys"])
    m.load_state_dict(state,strict=True)
    assert encode(m) == blob
    return m.eval()


def cost(method):
    k = len(pairs(method))
    banks = 9 if method == "independent_full" else 1
    dense = banks*16*48 + (0 if method=="uniform" else k*16*6) + k*(6*8 + 8*8 + 8)
    return dict(dense_macs=dense,banks=banks,scored_towers=k,
                extra={"mirror":"center 3x6, 18 pair rotations per event. cos and sin on 9 task angles per batch plus 3 region angles per event",
                       "gain":"center 3x6, 18 pair scalings per event",
                       "rank1":"center 3x6, three 6d dot products and 3x6 multiply-adds per event",
                       "bias":"18 gate additions per event",
                       "cart6":"3 fallback means, select 3 outputs"}.get(method,"none"))
