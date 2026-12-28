# MA-1032 — joint object code

Run from this folder with the mirror-cache Python environment, SAM2 checkout and source on PYTHONPATH. CPU torch 2.6, torchvision 0.21, transformers 4.57.1, scipy, Pillow, hydra-core, iopath. Use two torch threads and OPENBLAS_NUM_THREADS=1. Populate /dev/shm/vision using runs/models.sha256.

* sam from https://github.com/facebookresearch/sam2 at 2b90b9f5ceec907a1c18123530e92e794ad901a4
* sam.pt from https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
* clip.bin and config.json from https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/ (pytorch_model.bin and config.json)

Run python source/bridge.py development then python source/bridge.py fresh and python -m unittest discover -s tests. World generator adapted from MA-1031. Each mode gets the same image features and exact initial masks. The rank-k code projects centered features onto k fitted directions. A second linear map produces 256 pointer and four label scores. Each row charges both checkpoints/configs, serialized connector and torch.save initial outputs including masks and predicted labels. Excludes raw video and runtime caches. Prep shared per seed, fit timed separately, wall includes decoding twice, session serialization, propagation and scoring. F uses two cross-dilation iterations, not official DAVIS F. No gradient updates.
