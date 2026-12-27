import json,tempfile,shutil,os
from pathlib import Path
from train95 import main
base=Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
 os.chdir(tmp)
 Path('runs').mkdir()
 shutil.copy(base/'runs/dev.json','runs/dev.json')
 main(False)
 a,b=[json.loads((p/'runs/dev-heads.json').read_text()) for p in (base,Path.cwd())]
 assert len(a)==len(b)==24
 for x,y in zip(a,b):
  for key in ['k','m','head','pred','seed','cut']:assert x[key]==y[key],key
 print('24 dev replays matched')
