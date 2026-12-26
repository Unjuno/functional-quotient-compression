"""Build the pinned upstream CUDA extension without editing upstream files."""
import hashlib, os, subprocess, sys, tarfile, tempfile, urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'source'/'vendor'/'FBTT-Embedding'
CUB_URL='https://github.com/NVIDIA/cub/archive/refs/tags/1.8.0.tar.gz'
CUB_SHA256='025658f4c933cd2aa8cc88a559d013338d68de3fa639cc1f2b12cf61dc759667'

def _sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def ensure_tt_extension():
    try:
        import tt_embeddings
        return tt_embeddings
    except ImportError:
        pass
    if not os.environ.get('CUDA_HOME') and not Path('/usr/local/cuda/bin/nvcc').exists():
        raise RuntimeError('CUDA toolkit/nvcc is not present in the reviewed runtime')
    build=Path(tempfile.mkdtemp(prefix='ma1066-tt-build-')); archive=build/'cub.tar.gz'
    urllib.request.urlretrieve(CUB_URL,archive)
    if _sha(archive)!=CUB_SHA256: raise RuntimeError('CUB archive hash mismatch')
    with tarfile.open(archive,'r:gz') as tf: tf.extractall(build,filter='data')
    cub=next(p for p in build.iterdir() if p.is_dir() and p.name.startswith('cub-'))
    old=(VENDOR/'setup.py').read_text()
    arch=os.environ.get('TORCH_CUDA_ARCH_LIST','7.5;8.9').split(';')
    setup=old.replace('/usr/lib/cub-1.8.0',str(cub))
    setup=setup.replace("'-gencode=arch=compute_70,code=\"sm_70\"',",','.join(f"'-gencode=arch=compute_{a.replace('.','')},code=\"sm_{a.replace('.','')}\"'" for a in arch)+',')
    setup_path=build/'setup_ma1066.py'; setup_path.write_text(setup)
    # Build only from the pinned upstream C++/CUDA source copies; do not mutate the vendor snapshot.
    import shutil
    src=build/'src'; src.mkdir()
    for name in ['tt_embeddings.cpp','tt_embeddings_cuda.cu','tt_cuda_utils.cuh','hashtbl_cuda_utils.cuh']:
        shutil.copy2(VENDOR/name,src/name)
    shutil.copy2(setup_path,src/'setup.py')
    target=Path.home()/'.cache'/'ma1066-tt-extension'; target.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=src,check=True)
    ext=next(src.glob('tt_embeddings*.so'))
    out=target/ext.name; shutil.copy2(ext,out)
    sys.path.insert(0,str(target)); import tt_embeddings
    return tt_embeddings
