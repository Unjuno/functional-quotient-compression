"""Seed-paired training, allocation and exact serialization hooks."""
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import P
from model import Base, Private, lookup, encode, decode
from metrics import summary

BATCH=P["training"]["batch"]


def batches(n,seed,epoch):
    steps=list(torch.randperm(n,generator=torch.Generator().manual_seed(seed+313*epoch)).split(BATCH))
    if len(steps)>1 and len(steps[-1])==1:
        steps[-2:]=[torch.cat(steps[-2:])]
    return steps


@torch.no_grad()
def predict(m,sample):
    m.eval()
    return torch.cat([m(x) for x in sample.x.split(4096)])


@torch.no_grad()
def embed_train(m,train):
    assert not m.training
    values=[m.embed(x) for x in train.x.split(4096)]
    return tuple(torch.cat(part) for part in zip(*values))


def base_fit(method,seed,train,epochs,dev=None,checkpoint=None):
    torch.manual_seed(seed)
    start=time.perf_counter()
    m=Base.build(method,train)
    if method!="prior":
        opt=torch.optim.Adam(m.parameters(),lr=.003 if method=="dhe" else .01)
    else:
        assert epochs==0
    wall=time.perf_counter()-start
    hist,updates={},0
    for ep in range(1,epochs+1):
        m.train()
        start=time.perf_counter()
        for idx in batches(len(train),seed,ep):
            opt.zero_grad(set_to_none=True)
            z=m(train.x[idx])
            loss=F.binary_cross_entropy_with_logits(z,train.y[idx])
            loss.backward()
            opt.step()
            updates+=1
        wall+=time.perf_counter()-start
        if dev is not None and ep in P["training"]["base_epochs"]:
            m.eval()
            m.refresh()
            pred=predict(m,dev)
            hist[str(ep)]=dict(**summary(dev.y.numpy(),pred.numpy()),seconds=wall,
                               updates=updates,examples=ep*len(train))
            if checkpoint is not None:
                checkpoint(ep,m)
    m.eval()
    t=time.perf_counter()
    m.refresh()
    wall+=time.perf_counter()-t
    if method=="prior" and dev is not None:
        hist["0"]=dict(**summary(dev.y.numpy(),predict(m,dev).numpy()),seconds=wall,
                       updates=0,examples=len(train))
        if checkpoint is not None:
            checkpoint(0,m)
    return m,dict(epochs=epochs,hist=hist,train_s=wall,updates=updates,examples=max(epochs,1)*len(train))


def select_rows(train,keys):
    sl,active=lookup(keys,train.x[:,1])
    keep=active.nonzero(as_tuple=True)[0]
    assert len(keep)>=len(keys) and len(sl[keep].unique())==len(keys)
    return keep,sl[keep]


def private_fit(base,operator,keys,train,embeddings,selected,seed):
    start=time.perf_counter()
    m=Private(base,operator,keys)
    keep,slots=selected
    u,it=(a[keep] for a in embeddings)
    y=train.y[keep]
    opt=torch.optim.Adam([m.code],lr=.03)
    updates=0
    epochs=P["training"]["private_epochs"]
    for ep in range(1,epochs+1):
        for idx in batches(len(keep),seed,ep):
            opt.zero_grad(set_to_none=True)
            z=m.selected(u[idx],it[idx],slots[idx])
            loss=F.binary_cross_entropy_with_logits(z,y[idx])
            loss.backward()
            opt.step()
            updates+=1
    return m.eval(),dict(epochs=epochs,train_s=time.perf_counter()-start,
                          updates=updates,examples=epochs*len(keep),unique_rows=len(keep))


@torch.inference_mode()
def timed(m,sample,seed):
    x=sample.x[(torch.arange(512)+seed*127)%len(sample)]
    elapsed=[]
    for j in range(40):
        start=time.perf_counter_ns()
        m(x)
        duration=(time.perf_counter_ns()-start)*1.e-6
        if j>=8:
            elapsed.append(duration)
    return dict(qps=float(512000/np.mean(elapsed)),p50_ms=float(np.median(elapsed)),
                p95_ms=float(np.quantile(elapsed,.95)),batch=512,repeats=32)
