# MA-1069 status

Phase: SCREENING feasibility only. No training or audit data was opened.

Official implementation `facebookresearch/generative-recommenders@8f2707d403571aec909c347ebe8abce4f596eb98` requires CUDA: `main.py` sets `world_size=torch.cuda.device_count()` and passes it to `torch.multiprocessing.spawn`; the active worker has torch 2.6.0+cpu, CUDA unavailable, no `nvidia-smi`. The official ML-1M HSTU-large config sets 8 blocks, max sequence length 200, batch 128, 128 sampled negatives and 101 epochs. No CPU HSTU result can be substituted for the registered HSTU session-cache/P99 comparison. Keep registry status UNTESTED until a compatible GPU/runtime and task/objective data definition are available.
