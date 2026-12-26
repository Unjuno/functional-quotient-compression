"""AM-01 shared QR layouts, ordinary references and a self-describing CPU codec."""
import json
import math
import struct
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from panels import ARCH,BASES,NAMES
from data import prior
from model import D,DTYPES,Field,DHE,lookup,cost

assert D==ARCH["dimension"]==16


def ceildiv(n,m):
    return (n+m-1)//m


def native_size(n):
    m = math.ceil(math.sqrt(n))
    return m+ceildiv(n,m)


def layout(kind,nu,ni,m):
    if kind=="alias":
        return ceildiv(max(nu,ni),m),0,0
    if kind=="offset":
        return ceildiv(nu+ni,m),nu,0
    assert kind=="partial"
    return ceildiv(nu,m)+ceildiv(ni,m),0,ceildiv(nu,m)


@lru_cache(maxsize=128)
def geometry(kind,budget,nu,ni):
    if min(nu,ni)<=0:
        raise ValueError("Both fields require training keys")
    cap = native_size(nu)+native_size(ni)
    choices = []
    for m in range(1,min(nu,ni)+1):
        q,offset,qshift = layout(kind,nu,ni,m)
        if m+q<=cap:
            choices.append((m+q,m,q,offset,qshift))
    assert choices and budget in ARCH["budgets"]
    used,m,q,offset,qshift = (min if budget=="compact" else max)(choices)
    return dict(m=m,q=q,item_offset=offset,item_q_shift=qshift,physical_rows=used,
                independent_rows=cap)


def rotation(angles):
    c,s = angles.cos(),angles.sin()
    return torch.stack((c,-s,s,c),-1).reshape(*angles.shape,2,2)


def apply_pair(x,angle):
    a,b = x.view(-1,8,2).unbind(-1)
    c,s = angle.cos(),angle.sin()
    return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(1)


class Shared(nn.Module):
    def __init__(self,kind,budget,nu,ni):
        super().__init__()
        self.scheme = geometry(kind,budget,nu,ni)
        self.q = nn.Embedding(self.scheme["q"],D)
        self.r = nn.Embedding(self.scheme["m"],D)
        for weight in (self.q.weight,self.r.weight):
            nn.init.normal_(weight,std=.25/math.sqrt(2))

    def addresses(self,j,field):
        offset = self.scheme["item_offset"] if field else 0
        shift = self.scheme["item_q_shift"] if field else 0
        value = j+offset if offset else j
        return value//self.scheme["m"]+shift,value%self.scheme["m"]

    def forward(self,j,field):
        q,r = self.addresses(j,field)
        return self.q(q)+self.r(r)


class Predictor(nn.Module):
    def __init__(self,name,u,i):
        super().__init__()
        assert name in NAMES
        self.name = name
        self.op = name.split(".")[-1] if name not in BASES else "plain"
        fields = (u,i) if name!="prior" else (i,)
        assert all(k.ndim==1 and k.dtype==torch.int32 and (k[1:]>k[:-1]).all() for k in fields)
        if name=="prior":
            self.register_buffer("i",i.clone())
            self.register_buffer("values",torch.zeros(len(i)))
            self.register_buffer("default",torch.zeros(1))
            return
        initial = nn.Linear(D,1)
        self.bias = initial.bias
        if self.op=="block":
            self.blocks = nn.Parameter(torch.diag_embed(initial.weight.detach().view(8,2)))
        else:
            self.weight = initial.weight
        if name in BASES and name!="dhe":
            self.users = Field(name,u)
            self.movies = Field(name,i)
            return
        self.register_buffer("u",u.clone())
        self.register_buffer("i",i.clone())
        self.register_buffer("means",torch.zeros(2,D))
        if name=="dhe":
            self.decoder = DHE()
            return
        kind,budget,_ = name.split(".")
        self.book = Shared(kind,budget,len(u),len(i))
        if self.op in ("rotate","gain"):
            self.view = nn.Parameter(torch.zeros(2,8))
        if self.op=="film":
            self.view = nn.Parameter(torch.zeros(2,2,D))

    @classmethod
    def build(cls,name,train):
        u,i = (torch.unique(t,sorted=True) for t in train.x.unbind(1))
        m = cls(name,u,i)
        if name=="prior":
            scores,default = prior(train)
            m.values.copy_(torch.as_tensor(scores[i.numpy()]))
            m.default.fill_(default)
        return m

    def keys(self):
        if self.name=="prior":
            return None,self.i
        if hasattr(self,"users"):
            return self.users.keys,self.movies.keys
        return self.u,self.i

    @torch.no_grad()
    def refresh(self):
        if self.name=="prior":
            return
        if hasattr(self,"users"):
            self.users.refresh()
            self.movies.refresh()
            return
        for f,ids in enumerate(self.keys()):
            if self.name=="dhe":
                vectors = self.decoder(ids+400000*f)
            else:
                vectors = self.book(torch.arange(len(ids)),f)
            self.means[f].copy_(vectors.mean(0))

    def fields(self,x):
        if hasattr(self,"users"):
            return self.users(x[:,0]),self.movies(x[:,1])
        ix,known = lookup(self.u,x[:,0])
        jx,seen = lookup(self.i,x[:,1])
        if self.name=="dhe":
            u,i = self.decoder(torch.cat((x[:,0],x[:,1]+400000))).chunk(2)
        else:
            u,i = self.book(ix,0),self.book(jx,1)
        return torch.where(known[:,None],u,self.means[0]),torch.where(seen[:,None],i,self.means[1])

    def interact(self,u,i):
        if self.op=="rotate":
            u,i = apply_pair(u,self.view[0]),apply_pair(i,self.view[1])
        elif self.op=="gain":
            gu,gi = (1+self.view).repeat_interleave(2,1).unbind(0)
            u,i = u*gu,i*gi
        elif self.op=="film":
            u = u*(1+self.view[0,0])+self.view[0,1]
            i = i*(1+self.view[1,0])+self.view[1,1]
        elif self.op=="block":
            h = torch.bmm(i.view(-1,8,2).transpose(0,1),self.blocks.transpose(1,2))
            return (u*h.transpose(0,1).reshape(-1,D)).sum(1)+self.bias
        return torch.nn.functional.linear(u*i,self.weight,self.bias).flatten()

    def forward(self,x,ablate=None):
        assert ablate in (None,0,1)
        if self.name=="prior":
            if ablate==1:
                return self.default.expand(len(x))
            ix,ok = lookup(self.i,x[:,1])
            return torch.where(ok,self.values[ix],self.default)
        fields = list(self.fields(x))
        if ablate is not None:
            fallback = ((self.users,self.movies)[ablate].fallback if hasattr(self,"users")
                        else self.means[ablate])
            fields[ablate] = fallback.expand(len(x),-1)
        return self.interact(*fields)

    @torch.no_grad()
    def fold(self):
        assert self.op=="rotate"
        m = Predictor(self.name.replace(".rotate",".block"),self.u,self.i)
        a,b = rotation(self.view)
        h = torch.diag_embed(self.weight.view(8,2))
        clean = {k:t for k,t in self.state_dict().items() if k not in ("weight","view")}
        m.load_state_dict(dict(clean,blocks=a.transpose(-1,-2)@h@b),strict=True)
        return m.eval()


def address_stats(m):
    if not hasattr(m,"book"):
        return {}
    code = []
    ids = m.keys()
    for f,k in enumerate(ids):
        q,r = m.book.addresses(torch.arange(len(k)),f)
        pairs = q*m.book.scheme["m"]+r
        assert len(pairs.unique())==len(k)
        code.append((q.numpy(),r.numpy(),pairs.numpy()))
    overlap = [int(len(np.intersect1d(a,b))) for a,b in zip(*code)]
    assert overlap[2]==(min(map(len,ids)) if m.name.startswith("alias.") else 0)
    assert sum(len(np.union1d(code[0][i],code[1][i])) for i in (0,1))==m.book.scheme["physical_rows"]
    return dict(**m.book.scheme,common_q=overlap[0],common_r=overlap[1],common_pairs=overlap[2],
                user_ids=len(ids[0]),movie_ids=len(ids[1]),within_field_collisions=0)


CODEC = dict(version="MA1073-1",inputs="int32 userId movieId",output="logit rating >=4",
             format="little endian, JSON length u32 then JSON then contiguous raw arrays",
             keys="sorted int32, zero-based search, unknown gives paid mean before interaction",
             head="GMF or per-pair B. Rotate CCW on adjacent pairs. Gain uses 1+delta per pair. FiLM uses 1+delta and offset.",
             book="j=rank+field_offset, Q[j//m+field_q_shift]+R[j%m], user offsets 0",
             native="QR ceil sqrt per field add/multiply. TT three cube-root row modes, columns 2,2,4.",
             dhe="a,b hash %1000033, 2/1000032 -1, movie+400000, 3x48 BN eps1e-5 Mish then 16",
             prior="stored movie logits and global default")


def encode(m):
    parts,layout = [],[]
    for k,t in m.state_dict().items():
        dt = DTYPES[t.dtype]
        parts.append(t.detach().contiguous().numpy().astype(dt,copy=False).tobytes())
        layout.append((k,list(t.shape),dt))
    scheme = m.book.scheme if hasattr(m,"book") else None
    h = json.dumps(dict(CODEC,name=m.name,layout=layout,scheme=scheme),
                   separators=(",",":"),sort_keys=True).encode()
    return struct.pack("<I",len(h))+h+b"".join(parts)


def decode(raw):
    n, = struct.unpack("<I",raw[:4])
    h = json.loads(raw[4:4+n])
    assert all(h.get(k)==v for k,v in CODEC.items())
    pos = 4+n
    tensors = {}
    for name,shape,dt in h["layout"]:
        assert dt in DTYPES.values() and name not in tensors
        count = math.prod(shape)
        a = np.frombuffer(raw,dtype=dt,count=count,offset=pos)
        pos += count*np.dtype(dt).itemsize
        tensors[name] = torch.from_numpy(a.copy().reshape(shape))
    assert pos==len(raw)
    m = Predictor(h["name"],tensors.get("u",tensors.get("users.keys")),tensors.get("i",tensors.get("movies.keys")))
    m.load_state_dict(tensors,strict=True)
    assert encode(m)==raw
    return m.eval()


def compute(name):
    if name in BASES:
        result = cost(name)
        if name=="dhe":
            result["extra"]+=", two sorted-key lookups and fallback masks"
        if name.startswith("qr_"):
            result["extra"] = "two sorted-key lookups, four partition lookups, 32 composition and 16 Hadamard operations"
        return result
    op = name.split(".")[-1]
    extra = dict(plain="",gain=", 16 gain shifts, 32 multiplies",
                 film=", 32 gain shifts, 32 multiplies, 32 adds",
                 rotate=", 16 cos, 16 sin, 64 multiplies, 32 signed additions",
                 block=", 16 multiplies and 16 reduce/bias adds")[op]
    return dict(macs=32 if op=="block" else 16,
                extra="two sorted-key lookups, four QR lookups and 32 additions"+
                ("" if op=="block" else ", 16 Hadamard products")+extra)
