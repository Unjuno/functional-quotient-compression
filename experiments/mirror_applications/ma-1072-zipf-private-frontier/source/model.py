"""Paid DHE, QR, TT, full and private item controls for MA-1072."""
import json
import math
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import P, prior

D = P["architecture"]["dimension"]
BASES = tuple(P["baselines"])
TRAINED = tuple(m for m in BASES if m!="prior")
SIZES = {"bias":1,"gain":8,"rotate":8,"residual":16,"replace":16,"gain_res":24,"rotate_res":24}
assert tuple(SIZES)==tuple(P["private_methods"])


def lookup(keys,x):
    idx = torch.searchsorted(keys,x.contiguous()).clamp_max(len(keys)-1)
    return idx,keys[idx]==x


class TT(nn.Module):
    """Selected rows of a TT matrix with row modes b,b,b and column modes 2,2,4."""
    def __init__(self,n,rank):
        super().__init__()
        self.b = math.ceil(n**(1/3))
        while (self.b-1)**3>=n:
            self.b -= 1
        scale = (.25/rank)**(1/3)
        self.left = nn.Parameter(torch.randn(self.b,2,rank)*scale)
        self.mid = nn.Parameter(torch.randn(self.b,rank,2*rank)*scale)
        self.right = nn.Parameter(torch.randn(self.b,rank,4)*scale)
        self.rank = rank

    def forward(self,idx):
        a = self.left[idx//(self.b**2)]
        b = self.mid[idx//self.b%self.b]
        c = self.right[idx%self.b]
        l = torch.bmm(a,b).reshape(len(idx),4,self.rank)
        return torch.bmm(l,c).flatten(1)


class QR(nn.Module):
    def __init__(self,n,mode):
        super().__init__()
        self.base = math.ceil(math.sqrt(n))
        self.add = mode=="qr_add"
        self.q = nn.Embedding(math.ceil(n/self.base),D)
        self.r = nn.Embedding(self.base,D)
        sd = .25/math.sqrt(2) if self.add else .5
        nn.init.normal_(self.q.weight,std=sd)
        nn.init.normal_(self.r.weight,std=sd)

    def forward(self,idx):
        q,r = self.q(idx//self.base),self.r(idx%self.base)
        return q+r if self.add else q*r


class Field(nn.Module):
    def __init__(self,kind,keys):
        super().__init__()
        assert keys.dtype==torch.int32 and (keys[1:]>keys[:-1]).all()
        self.register_buffer("keys",keys.clone())
        self.register_buffer("fallback",torch.zeros(D))
        if kind=="full":
            self.emb = nn.Embedding(len(keys),D)
            nn.init.normal_(self.emb.weight,std=.25)
        elif kind.startswith("qr_"):
            self.emb = QR(len(keys),kind)
        elif kind in ("tt4","tt8"):
            self.emb = TT(len(keys),int(kind[2:]))
        else:
            raise ValueError(kind)

    def forward(self,ids):
        idx,known = lookup(self.keys,ids)
        return torch.where(known[:,None],self.emb(idx),self.fallback)

    @torch.no_grad()
    def refresh(self):
        self.fallback.copy_(self.emb(torch.arange(len(self.keys))).mean(0))


class DHE(nn.Module):
    def __init__(self):
        super().__init__()
        rng = np.random.Generator(np.random.PCG64(107272))
        self.register_buffer("a",torch.from_numpy(rng.integers(1,1000033,64,dtype=np.int64)))
        self.register_buffer("b",torch.from_numpy(rng.integers(0,1000033,64,dtype=np.int64)))
        layers = []
        for width in (64,48,48):
            layers += [nn.Linear(width,48), nn.BatchNorm1d(48), nn.Mish()]
        self.net = nn.Sequential(*layers,nn.Linear(48,D))

    def hash(self,x):
        idx = (x.long()[:,None] * self.a + self.b).remainder(1000033)
        return idx.float()*(2./1000032)-1

    def forward(self,x):
        return self.net(self.hash(x))


class Base(nn.Module):
    def __init__(self,method,u=None,i=None):
        super().__init__()
        assert method in BASES
        self.method = method
        if method=="prior":
            self.register_buffer("keys",i.clone())
            self.register_buffer("values",torch.zeros(len(i)))
            self.register_buffer("fallback",torch.zeros(1))
            return
        self.head = nn.Linear(D,1)
        if method=="dhe":
            self.decoder = DHE()
        else:
            self.users = Field(method,u)
            self.items = Field(method,i)

    @classmethod
    def build(cls,method,data):
        if method=="dhe":
            return cls(method)
        u,i = (torch.unique(x,sorted=True) for x in data.x.unbind(1))
        m = cls(method,u,i)
        if method=="prior":
            scores,default = prior(data)
            m.values.copy_(torch.as_tensor(scores[i.numpy()]))
            m.fallback.fill_(default)
        return m

    def refresh(self):
        if self.method not in ("prior","dhe"):
            self.users.refresh()
            self.items.refresh()

    def embed(self,x):
        if self.method=="dhe":
            return self.decoder(torch.cat((x[:,0],x[:,1]+400000))).chunk(2,dim=0)
        return self.users(x[:,0]),self.items(x[:,1])

    def forward(self,x):
        if self.method=="prior":
            ix,active = lookup(self.keys,x[:,1])
            return torch.where(active,self.values[ix],self.fallback)
        u,i = self.embed(x)
        return self.head(u*i).flatten()


def transformed(y,code,kind):
    if kind=="replace":
        return code
    if kind=="residual":
        return y+code
    if kind.startswith("gain"):
        out = y*(1+code[:,:8].repeat_interleave(2,dim=1))
    elif kind.startswith("rotate"):
        a,b = y[:,::2],y[:,1::2]
        c,s = code[:,:8].cos(),code[:,:8].sin()
        out = torch.stack((c*a-s*b,s*a+c*b),dim=-1).flatten(1)
    else:
        raise ValueError(kind)
    return out + code[:,8:] if kind.endswith("_res") else out


class Private(nn.Module):
    """The base is immutable in allocation fits. No training cache in this module."""
    def __init__(self,base,kind,keys):
        super().__init__()
        assert base.method=="dhe" and kind in SIZES
        assert keys.dtype==torch.int32 and (keys[1:]>keys[:-1]).all()
        self.method = kind
        self.base = base.eval().requires_grad_(False)
        self.register_buffer("keys",keys.clone())
        self.code = nn.Parameter(torch.zeros(len(keys),SIZES[kind]))
        if kind=="replace":
            with torch.no_grad():
                self.code.copy_(self.base.decoder(keys+400000))

    def selected(self,u,i,indices):
        code = self.code[indices]
        if self.method=="bias":
            return self.base.head(u*i).flatten()+code[:,0]
        return self.base.head(u*transformed(i,code,self.method)).flatten()

    def forward(self,x):
        u,i = self.base.embed(x)
        ix,active = lookup(self.keys,x[:,1])
        if self.method=="bias":
            return self.base.head(u*i).flatten() + self.code[ix,0]*active
        # Dense batch evaluates even non-selected rows, then masks. Charge this work.
        y = torch.where(active[:,None],transformed(i,self.code[ix],self.method),i)
        return self.base.head(u*y).flatten()


SCHEMA = dict(codec="ma1072-v1",inputs="int32 userId, movieId",outputs="logit rating >=4",
              common="16d GMF with linear head. prior is table of logits and global default",
              fallback="sorted keys, unseen fields to stored means, unseen private to DHE",
              hash="(id*a+b)%1000033, scale 2/1000032 -1, movie offset 400000, 64 inputs",
              decoder="3x[linear48 BN(eps=1e-5) Mish] linear16",
              tables="QR ceil sqrt base, TT ceil cube root modes 2 2 4, rank in tag",
              private="adjacent gain or radians, optional 16 additive values. bias acts on logit")
DTYPES = {torch.float32:"<f4",torch.int32:"<i4",torch.int64:"<i8"}


def encode(model):
    parts,layout=[],[]
    for name,value in model.state_dict().items():
        dtype=DTYPES[value.dtype]
        layout.append((name,list(value.shape),dtype))
        parts.append(value.detach().contiguous().numpy().astype(dtype,copy=False).tobytes())
    header=json.dumps(dict(SCHEMA,method=model.method,layout=layout),sort_keys=True,separators=(",",":")).encode()
    return struct.pack("<I",len(header))+header+b"".join(parts)


def decode(blob):
    n, = struct.unpack("<I",blob[:4])
    header=json.loads(blob[4:4+n])
    assert all(header[k]==v for k,v in SCHEMA.items())
    state,pos={},4+n
    for key,shape,dtype in header["layout"]:
        assert dtype in DTYPES.values()
        count=math.prod(shape)
        state[key]=torch.from_numpy(np.frombuffer(blob,dtype,count=count,offset=pos).copy().reshape(shape))
        pos+=count*np.dtype(dtype).itemsize
    assert pos==len(blob)
    method=header["method"]
    if method in SIZES:
        m=Private(Base("dhe"),method,state["keys"])
    elif method=="prior":
        m=Base(method,i=state["keys"])
    else:
        m=Base(method,state.get("users.keys"),state.get("items.keys"))
    m.load_state_dict(state,strict=True)
    assert encode(m)==blob
    return m.eval()


def cost(method):
    extra="two key lookups, 16 Hadamard products"
    macs=16
    if method=="prior":
        macs,extra=0,"one key lookup"
    elif method in ("dhe",*SIZES):
        macs+=2*(64*48+2*48*48+48*16)
        extra="128 integer hashes, 2x144 BN and Mish, 16 Hadamard products"
        if method in SIZES:
            extra+=", one key lookup and dense "+method+" on every query"
            if method.startswith("rotate"):
                extra+=", 8 sin, 8 cos, 32 multiplies, 16 signed adds"
    elif method.startswith("tt"):
        rank=int(method[2:])
        macs+=2*(4*rank*rank+16*rank)
        extra+=", 6 core lookups"
    elif method.startswith("qr"):
        extra+=", 4 partition lookups, 32 compositional operations"
    return dict(macs=macs,extra=extra)
