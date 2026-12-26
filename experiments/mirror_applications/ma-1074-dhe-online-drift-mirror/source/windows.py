#!/usr/bin/env python3
"""MA-1074 data-only chronological window audit; never reads final audit labels."""
import hashlib, json, urllib.request, zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; ARCHIVE=Path('/tmp/ma1074-ml1m.zip')
P=json.loads((ROOT/'PROTOCOL.json').read_text())
def h(s): return int(hashlib.sha256(s.encode()).hexdigest(),16)%10
def excluded(u,i): return h(f'{u}:{i}')==9 or (h(f'{u}:{i}')!=9 and h(f'MA-1064:{u}:{i}')==9)
def load():
 if not ARCHIVE.exists():urllib.request.urlretrieve(P['dataset']['source'],ARCHIVE)
 if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=P['dataset']['archive_sha256']:raise ValueError('archive hash mismatch')
 with zipfile.ZipFile(ARCHIVE) as z:
  rows=[]
  for line in z.read('ml-1m/ratings.dat').decode('latin1').splitlines():
   us,is_,rs,ts=line.split('::');u=int(us);i=int(is_);t=int(ts)
   if not excluded(u,i):rows.append((t,u,i,int(int(rs)>=4)))
 rows.sort(key=lambda r:(r[0],r[1],r[2]));n=len(rows);base=int(.5*n);win=int(.1*n)
 chunks=[rows[:base]]+[rows[base+j*win:base+(j+1)*win] for j in range(4)]
 return chunks[:5]
if __name__=='__main__':
 c=load();summary=[]
 for j,x in enumerate(c):
  a=np.asarray([r[3] for r in x]);summary.append({'window':j,'rows':len(x),'positive_rate':float(a.mean()),'start_ts':x[0][0],'end_ts':x[-1][0]})
 out={'experiment_id':'MA-1074','audit_opened':False,'windows':summary};(ROOT/'runs'/'window_summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
