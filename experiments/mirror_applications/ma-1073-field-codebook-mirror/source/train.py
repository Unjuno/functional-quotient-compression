#!/usr/bin/env python3
"""MA-1073 CPU development screen; audit path intentionally absent."""
import argparse, hashlib, io, json, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'runs'; ARCHIVE=Path('/tmp/ma1073-ml1m.zip')
P=json.loads((ROOT/'PROTOCOL.json').read_text()); SEEDS=P['development']['seeds']; EPOCHS=P['development']['epochs']
MAX={'user':6040,'item':3952,'gender':2,'age':7,'occupation':21,'zip':10000,'genre':18}; FIELDS=list(MAX); D=16

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def old_audit(u,i):
 h=lambda s:int(hashlib.sha256(s.encode()).hexdigest(),16)%10
 return h(f'{u}:{i}')==9 or (h(f'{u}:{i}')!=9 and h(f'MA-1064:{u}:{i}')==9)
def load_rows():
 if not ARCHIVE.exists(): urllib.request.urlretrieve(P['dataset']['source'],ARCHIVE)
 if sha(ARCHIVE)!=P['dataset']['archive_sha256']:raise ValueError('archive hash mismatch')
 z=zipfile.ZipFile(ARCHIVE); users={}
 for line in z.read('ml-1m/users.dat').decode('latin1').splitlines():
  uid,g,a,o,zipc=line.split('::'); users[int(uid)]=(int(g=='M'),int(a),int(o),int(zipc[:3]))
 genres={}
 for line in z.read('ml-1m/movies.dat').decode('latin1').splitlines():
  mid,title,g=line.split('::'); genres[int(mid)]=g.split('|')
 genre_names=sorted({g for gs in genres.values() for g in gs}); gmap={g:i for i,g in enumerate(genre_names)}; rows=[]
 for line in z.read('ml-1m/ratings.dat').decode('latin1').splitlines():
  us,ms,rs,ts=line.split('::'); u=int(us); i=int(ms); t=int(ts)
  if old_audit(u,i):continue
  rows.append((u,i,*users[u],[gmap[x] for x in genres[i]],int(rs),t))
 rows.sort(key=lambda x:(x[-1],x[0],x[1])); n=len(rows); a=int(.70*n); b=int(.85*n)
 def pack(rs):return [(r[0],r[1],r[2],r[3],r[4],r[5],r[6],int(r[7]>=4),r[8]) for r in rs]
 MAX['zip']=max(int(r[5]) for r in rows)+1; MAX['zip']=max(int(u[3]) for u in users.values())+1; return pack(rows[:a]),pack(rows[a:b]),len(rows)-n,genre_names
def tensors(rows):
 cats=np.asarray([[r[0],r[1],r[2],{1:0,18:1,25:2,35:3,45:4,50:5,56:6}[r[3]],r[4],r[5]] for r in rows],np.int64); genre=np.zeros((len(rows),MAX['genre']),np.float32)
 for j,r in enumerate(rows): genre[j,r[6]]=1/len(r[6])
 return cats,genre,np.asarray([r[7] for r in rows],np.float32)
class Model(nn.Module):
 def __init__(self,method,codebook_size=1024):
  super().__init__(); self.method=method; self.codebook_size=codebook_size
  if method in ('independent','qr'):
   dim=D if method=='independent' else D//2
   self.tables=nn.ModuleDict({f:nn.Embedding(MAX[f]+1,dim) for f in FIELDS if f!='genre'}); self.genre_table=nn.Embedding(MAX['genre'],dim)
   if method=='qr':
    self.tables2=nn.ModuleDict({f:nn.Embedding(MAX[f]+1,D//2) for f in FIELDS if f!='genre'}); self.genre_table2=nn.Embedding(MAX['genre'],D//2)
  else:
   self.code_dim=8; self.codebook=nn.Sequential(nn.Linear(self.code_dim,32),nn.Mish(),nn.Linear(32,D)); self.field_code=nn.ModuleDict({f:nn.Embedding(MAX[f]+1,self.code_dim) for f in FIELDS if f!='genre'}); self.genre_code=nn.Embedding(MAX['genre'],self.code_dim)
   if method in ('mirror','gate'): self.view=nn.ParameterDict({f:nn.Parameter(torch.zeros(8)) for f in FIELDS})
   if method=='gate': self.scale=nn.ParameterDict({f:nn.Parameter(torch.ones(D)) for f in FIELDS})
  self.head=nn.Sequential(nn.Linear(D,32),nn.Mish(),nn.Linear(32,1))
 def vec(self,field,ids):
  if self.method in ('independent','qr'):
   a=self.genre_table(ids) if field=='genre' else self.tables[field](ids)
   if self.method=='qr':
    b=self.genre_table2(ids) if field=='genre' else self.tables2[field](ids); return torch.cat((a,b),-1)
   return a
  codes=self.genre_code(ids) if field=='genre' else self.field_code[field](ids)
  x=self.codebook(codes)
  if self.method=='mirror':
   ang=self.view[field]; q=x.reshape(-1,8,2); c=ang.cos(); s=ang.sin(); x=torch.stack((c*q[:,:,0]-s*q[:,:,1],s*q[:,:,0]+c*q[:,:,1]),-1).reshape(-1,D)
  elif self.method=='gate': x=x*self.scale[field]
  return x
 def forward(self,cats,genres):
  xs=[self.vec(f,cats[:,j]) for j,f in enumerate(FIELDS[:-1])]
  if self.method in ('independent','qr'):
   gv=genres @ self.genre_table.weight
   if self.method=='qr': gv=torch.cat((gv,genres @ self.genre_table2.weight),-1)
  else:
   gv=self.codebook(genres @ self.genre_code.weight)
   if self.method=='mirror':
    ang=self.view['genre'];q=gv.reshape(-1,8,2);c=ang.cos();s=ang.sin();gv=torch.stack((c*q[:,:,0]-s*q[:,:,1],s*q[:,:,0]+c*q[:,:,1]),-1).reshape(-1,D)
   elif self.method=='gate': gv=gv*self.scale['genre']
  return self.head(torch.stack(xs+[gv],0).sum(0)).squeeze(-1)
def fit(model,tr,dev,seed,epochs):
 cats,genre,y=tensors(tr);vc,vg,vy=tensors(dev);cats=torch.from_numpy(cats);genre=torch.from_numpy(genre);y=torch.from_numpy(y);vc=torch.from_numpy(vc);vg=torch.from_numpy(vg);vy=torch.from_numpy(vy);opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-6);hist={};start=time.perf_counter();updates=0
 for ep in range(1,epochs+1):
  model.train();order=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed+ep*313))
  for st in range(0,len(y),2048):
   ix=order[st:st+2048];opt.zero_grad(set_to_none=True);pred=model(cats[ix],genre[ix]);loss=F.binary_cross_entropy_with_logits(pred,y[ix]);loss.backward();opt.step();updates+=1
  model.eval()
  with torch.no_grad():p=model(vc,vg).numpy()
  from sklearn.metrics import roc_auc_score,log_loss
  prob=1/(1+np.exp(-np.clip(p,-60,60)));hist[str(ep)]={'auc':float(roc_auc_score(vy,prob)),'logloss':float(log_loss(vy,prob,labels=[0,1]))}
 return hist,{'wall_seconds':time.perf_counter()-start,'updates':updates,'train_examples':len(y)*epochs}
def payload(model):
 b=io.BytesIO();torch.save(model.state_dict(),b);meta=json.dumps({'method':model.method,'fields':FIELDS,'D':D,'genre_mode':'first_genre_only_dev_runner'},sort_keys=True,separators=(',',':')).encode();return len(b.getvalue())+len(meta)
def run_dev():
 torch.set_num_threads(1);tr,dv,excluded,gn=load_rows();out={'experiment_id':'MA-1073','audit_opened':False,'train_rows':len(tr),'dev_rows':len(dv),'excluded_prior_audit_pairs':excluded,'genre_count':len(gn),'methods':{}}
 # Development feasibility screen amendment DEV-01: deterministic 10% train/dev rows, one seed, one epoch.
 tr=tr[::10]; dv=dv[::10]; seeds=SEEDS[:1]
 for method in ['independent','qr','shared','gate','mirror']:
  out['methods'][method]={}
  for seed in seeds:
   torch.manual_seed(seed);m=Model(method);hist,comp=fit(m,tr,dv,seed,1);out['methods'][method][str(seed)]={'metrics':hist,'compute':comp,'payload_bytes':payload(m)}
 RUNS.mkdir(parents=True,exist_ok=True);(RUNS/'development.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':'development_complete','train_rows':len(tr),'dev_rows':len(dv),'audit_opened':False},indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['dev'],required=True);ap.parse_args();run_dev()
