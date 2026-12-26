#!/usr/bin/env python3
"""Deterministic CPU screen for MA-1063. Audit is opened only after FRESH_FREEZE."""
import argparse, hashlib, json, math, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

K=128; DIM=32

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dense_hash(ids,salt):
    rng=np.random.default_rng(0+salt); p=1000033; m=1000000; k=128
    aa=rng.integers(1,p,size=k,dtype=np.int64); bb=rng.integers(0,p,size=k,dtype=np.int64)
    idx=((ids[:,None].astype(np.int64)*aa+bb)%p)%m
    vals=np.random.default_rng(0).uniform(-1,1,size=m).astype(np.float32)
    return vals[idx]
class Decoder(nn.Module):
    def __init__(self):
        super().__init__(); blocks=[]; d=K
        for _ in range(4): blocks += [nn.Linear(d,64),nn.BatchNorm1d(64),nn.Mish()]; d=64
        blocks += [nn.Linear(64,32)]; self.net=nn.Sequential(*blocks)
    def forward(self,x): return self.net(x)
def metric(logits,y):
    from sklearn.metrics import roc_auc_score, log_loss
    p=1/(1+np.exp(-np.clip(np.asarray(logits,dtype=np.float64),-60,60)))
    return {'auc':float(roc_auc_score(y,p)), 'logloss':float(log_loss(y,p,labels=[0,1]))}
