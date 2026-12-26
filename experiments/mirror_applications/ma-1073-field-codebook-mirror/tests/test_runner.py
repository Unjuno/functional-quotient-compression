import importlib.util
from pathlib import Path
import torch
p=Path(__file__).resolve().parents[1]/'source'/'train.py'
s=importlib.util.spec_from_file_location('ma1073_runner',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_all_methods_forward_multi_genre():
 cats=torch.tensor([[1,2,1,2,3,123],[2,4,0,3,1,456]],dtype=torch.long)
 genre=torch.zeros((2,m.MAX['genre']));genre[0,0]=.5;genre[0,1]=.5;genre[1,2]=1
 for method in ['independent','qr','shared','gate','mirror']:
  model=m.Model(method);out=model(cats,genre);assert out.shape==(2,) and torch.isfinite(out).all()
def test_views_have_same_base_shape():
 base=m.Model('shared');mirror=m.Model('mirror');gate=m.Model('gate')
 assert base.head[0].in_features==mirror.head[0].in_features==gate.head[0].in_features==m.D
 assert all(x.shape==(8,) for x in mirror.view.values())
