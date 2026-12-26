#!/usr/bin/env python3
"""MA-1072 CPU development-only shared/private DHE frontier screen."""
import argparse, copy, hashlib, importlib.util, json, time, urllib.request, zipfile, io
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]; RUNS=ROOT/'runs'; ARCHIVE=Path('/tmp/ma1072-ml1m.zip')
P=json.loads((ROOT/'PROTOCOL.json').read_text()); CUTS=P['frequency_cutoffs']; SEEDS=P['development']['seeds']; EPOCHS=P['development']['epochs']; NU,NI=6040,3952
BASE=ROOT/'source'/'dhe_base_reference.py'; spec=importlib.util.spec_from_file_location('dhe_base',BASE); B=importlib.util.module_from_spec(spec); spec.loader.exec_module(B)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ensure_archive():
    if not ARCHIVE.exists(): urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip',ARCHIVE)
    if ARCHIVE.stat().st_size!=5917549 or sha(ARCHIVE)!='a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20': raise ValueError('MovieLens archive hash/size mismatch')
def old_audit(u,i):
    h=lambda s:int(hashlib.sha256(s.encode()).hexdigest(),16)%10
    return h(f'{u}:{i}')==9 or (h(f'{u}:{i}')!=9 and h(f'MA-1064:{u}:{i}')==9)
def read_dev():
    ensure_archive(); rows=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for line in z.read('ml-1m/ratings.dat').decode('latin1').splitlines():
            us,its,rs,ts=line.split('::'); u=int(us); i=int(its); t=int(ts)
            if not old_audit(u,i): rows.append((u,i,int(rs),t))
    rows.sort(key=lambda r:(r[3],r[0],r[1])); n=len(rows); a=int(.70*n); b=int(.85*n)
    tr=np.asarray([r[:3] for r in rows[:a]],dtype=np.int64); dv=np.asarray([r[:3] for r in rows[a:b]],dtype=np.int64)
    assert tr[:,2].size and dv[:,2].size and rows[a-1][3] <= rows[a][3] <= rows[b-1][3]
    pairs=lambda x:set((int(u),int(i)) for u,i,_ in x)
    assert not (pairs(tr)&pairs(dv))
    return tr,dv,len(rows)-n

def ids_by_cut(tr,cut):
    counts=np.bincount(tr[:,1],minlength=NI+1); return np.flatnonzero((counts>0)&(counts<=cut)).astype(np.int64)
def ids_by_budget(tr,budget):
    counts=np.bincount(tr[:,1],minlength=NI+1); ids=np.flatnonzero(counts>0); order=np.lexsort((ids,-counts[ids])); return ids[order[:budget]].astype(np.int64)
def hash_tables():
    hu=np.zeros((NU+1,128),np.float32); hi=np.zeros((NI+1,128),np.float32)
    hu[1:]=B.dense_hash(np.arange(1,NU+1,dtype=np.int64),0); hi[1:]=B.dense_hash(np.arange(1,NI+1,dtype=np.int64),1000000)
    return torch.from_numpy(hu),torch.from_numpy(hi)
class Base(nn.Module):
    def __init__(self):
        super().__init__(); self.decoder=B.Decoder(); self.head=nn.Linear(32,1); self.hu,self.hi=hash_tables()
    def embed(self,ids,role): return self.decoder((self.hu if role==0 else self.hi)[ids])
    def forward(self,u,i): return self.head(self.embed(u,0)*self.embed(i,1)).squeeze(-1)
class Alloc(nn.Module):
    def __init__(self,base,kind,ids):
        super().__init__(); self.base=base; self.kind=kind; self.ids=ids
        for p in self.base.parameters(): p.requires_grad_(False)
        self.slot=torch.full((NI+1,),-1,dtype=torch.long)
        if len(ids): self.slot[torch.as_tensor(ids)]=torch.arange(len(ids))
        init=torch.zeros((len(ids),48 if kind=='mirror_residual' else (16 if kind=='mirror' else 32)))
        if kind=='replace' and len(ids):
            with torch.no_grad(): init=base.embed(torch.as_tensor(ids,dtype=torch.long),1).detach().clone()
        self.code=nn.Parameter(init)
    def train(self,mode=True):
        super().train(mode); self.base.eval(); return self
    def forward(self,u,i):
        with torch.no_grad(): x=self.base.embed(u,0); y=self.base.embed(i,1)
        sl=self.slot[i]; active=sl>=0; ix=sl.clamp_min(0)
        if self.kind=='residual': y=y+self.code[ix]*active[:,None]
        elif self.kind=='replace': y=torch.where(active[:,None],self.code[ix],y)
        elif self.kind in ('mirror','mirror_residual'):
            ang=self.code[ix,:16]; q=y.reshape(-1,16,2); c=torch.cos(ang); s=torch.sin(ang)
            z=torch.stack((c*q[:,:,0]-s*q[:,:,1],s*q[:,:,0]+c*q[:,:,1]),-1).reshape(-1,32)
            y=torch.where(active[:,None],z,y)
            if self.kind=='mirror_residual': y=y+self.code[ix,16:48]*active[:,None]
        return self.base.head(x*y).squeeze(-1)

def evaluate(model,rows,train_rows):
    from sklearn.metrics import roc_auc_score,log_loss
    u=torch.from_numpy(rows[:,0].astype(np.int64)); i=torch.from_numpy(rows[:,1].astype(np.int64)); y=(rows[:,2]>=4).astype(np.float32); model.eval(); outs=[]
    with torch.no_grad():
        for st in range(0,len(y),4096): outs.extend(model(u[st:st+4096],i[st:st+4096]).numpy().tolist())
    prob=1/(1+np.exp(-np.clip(np.asarray(outs),-60,60)))
    freq=np.bincount(train_rows[:,1],minlength=NI+1)[rows[:,1]]; result={'auc':float(roc_auc_score(y,prob)),'logloss':float(log_loss(y,prob,labels=[0,1]))}; result['item_freq_le5']={'n':int((freq<=5).sum()),'auc':float(roc_auc_score(y[freq<=5],prob[freq<=5])) if len(np.unique(y[freq<=5]))==2 else None,'logloss':float(log_loss(y[freq<=5],prob[freq<=5],labels=[0,1])) if (freq<=5).any() else None}; result['item_freq_le20']={'n':int((freq<=20).sum()),'auc':float(roc_auc_score(y[freq<=20],prob[freq<=20])) if len(np.unique(y[freq<=20]))==2 else None,'logloss':float(log_loss(y[freq<=20],prob[freq<=20],labels=[0,1])) if (freq<=20).any() else None}; return result
def payload_bytes(model,method,ids,metadata):
    # Count all actual torch-serialized inference tensors and deterministic reconstruction metadata.
    buf=io.BytesIO(); torch.save(model.state_dict(),buf); n=len(buf.getvalue())
    meta={'method':method,'selected_ids':[int(x) for x in ids], 'hash_dim':128,'embedding_dim':32,'mirror_angles':16 if method in ('mirror','mirror_residual') else 0,'metadata':metadata}
    return n+len(json.dumps(meta,sort_keys=True,separators=(',',':')).encode())
def fit(model,tr,dv,seed,epochs,train_all):
    torch.manual_seed(seed); u=torch.from_numpy(tr[:,0].astype(np.int64)); i=torch.from_numpy(tr[:,1].astype(np.int64)); y=torch.from_numpy((tr[:,2]>=4).astype(np.float32)); opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=1e-6); out={}; start=time.perf_counter(); updates=0
    for ep in range(1,epochs+1):
        model.train(); gen=torch.Generator().manual_seed(seed+ep*313); order=torch.randperm(len(y),generator=gen)
        for st in range(0,len(y),4096):
            ix=order[st:st+4096]; opt.zero_grad(set_to_none=True); pred=model(u[ix],i[ix]); loss=F.binary_cross_entropy_with_logits(pred,y[ix]); loss.backward(); opt.step(); updates+=1
        if dv is not None: out[str(ep)]=evaluate(model,dv,tr)
    return out,{'wall_seconds':time.perf_counter()-start,'updates':updates,'train_examples':len(tr)*epochs}

def run_dev():
    torch.set_num_threads(1); tr,dv,excluded=read_dev(); mid=len(dv)//2; dv_select=dv[:mid]; dv_eval=dv[mid:]; out={'experiment_id':'MA-1072','audit_opened':False,'train_rows':len(tr),'dev_rows':len(dv),'excluded_previous_audit_rows':excluded,'methods':{},'selection':None}
    item_freq=np.bincount(tr[:,1],minlength=NI+1)
    # Each seed gets one shared base training. All allocation conditions reuse that
    # frozen seed-matched base, so allocation comparisons do not pay repeated base fitting.
    bases={}
    for seed in SEEDS:
        torch.manual_seed(seed); base=Base(); hist,comp=fit(base,tr,dv,seed,1,True)
        bases[seed]=copy.deepcopy(base)
        out['methods'].setdefault('shared_dhe',{})[str(seed)]={'metrics':hist,'compute':comp,'payload_bytes':payload_bytes(base,'shared_dhe',[],{'split':'dev','seed':seed})}
    for cut in [5,20]:
        selected=ids_by_cut(tr,cut)
        for kind in ['residual','replace','mirror','mirror_residual']:
            for seed in SEEDS:
                model=Alloc(copy.deepcopy(bases[seed]),kind,selected)
                hist,comp=fit(model,tr,dv,seed,1,False)
                out['methods'].setdefault(kind,{})[f'{cut}:{seed}']={'metrics':hist,'compute':comp,'selected_items':len(selected),'selected_frequency_sum':int(item_freq[selected].sum()),'payload_bytes':payload_bytes(model,kind,selected,{'split':'dev','seed':seed})}
    for budget in [256]:
        selected=ids_by_budget(tr,budget)
        for kind in ['residual','replace','mirror','mirror_residual']:
            for seed in SEEDS:
                model=Alloc(copy.deepcopy(bases[seed]),kind,selected)
                hist,comp=fit(model,tr,dv,seed,1,False)
                out['methods'].setdefault(kind,{})[f'budget{budget}:{seed}']={'metrics':hist,'compute':comp,'selected_items':len(selected),'allocation':'train-frequency head','selected_frequency_sum':int(item_freq[selected].sum()),'payload_bytes':payload_bytes(model,kind,selected,{'split':'dev','seed':seed})}
    # Development-only utility allocation: rank items by binary-label entropy on the first chronological half of dev.
    # Evaluation uses the second chronological half; no audit rows are read.
    utility_rows={}
    for iid in np.unique(dv_select[:,1]):
        yy=(dv_select[dv_select[:,1]==iid,2]>=4).astype(np.float32)
        if len(yy)<2: score=float('-inf')
        else:
            p=float(np.clip(yy.mean(),1e-6,1-1e-6)); score=float(-(p*np.log(p)+(1-p)*np.log(1-p))*np.sqrt(len(yy)))
        utility_rows[int(iid)]=score
    allids=np.asarray(list(utility_rows),dtype=np.int64); utility_ids=allids[np.argsort([utility_rows[int(i)] for i in allids])[::-1][:256]]
    for kind in ['residual','mirror','mirror_residual']:
        for seed in SEEDS:
            model=Alloc(copy.deepcopy(bases[seed]),kind,utility_ids); hist,comp=fit(model,tr,dv_eval,seed,1,False)
            out['methods'].setdefault(kind,{})[f'utility256:{seed}']={'metrics':hist,'compute':comp,'selected_items':len(utility_ids),'allocation':'dev-selection-half item entropy x sqrt(count)','payload_bytes':payload_bytes(model,kind,utility_ids,{'selection':'first chronological half of dev','evaluation':'second chronological half of dev','seed':seed})}
    out['audit_opened']=False; RUNS.mkdir(parents=True,exist_ok=True); (RUNS/'development.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({'status':'development_complete','train_rows':len(tr),'dev_rows':len(dv),'audit_opened':False},indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['dev'],required=True); a=ap.parse_args(); run_dev()
