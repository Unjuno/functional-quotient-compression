# Device evidence · MA-1076

## Local checks

The [local inventory](runs/device/metrics.json) reports PyTorch 2.6.0 CPU, zero CUDA devices and no nvidia-smi, nvcc, Nsight Systems or Compute. A second probe with the official nvidia-ml-py 12.575.51 wheel found no NVML library. No CPU timing, estimated MACs or software hit count measures HBM bandwidth or hardware cache misses.

## External preflight

An owner-selected plan can be prepared for a **device inventory**, distinct from the research evaluation. This is a correction to the historical assumption that no owner-selected profile is available. The preparation below did not launch a GPU workload.

1. Inspection at [the G/H freeze](FREEZE.json) returned a manifest error. That revision inherited an earlier training contract. The legacy entry point belongs to MA-1066.
2. The small inventory-only commit `5e4d381cf019b8572f37c94db8d446d5178affaa` used a single verified pure Python NVML wheel and a dedicated evaluation entry point. The manifest, lock, immutable source and metrics output passed. The service also required a checkpoint output for this evaluation.
3. Commit `30357f9ce6c23ec266c4438858d2b04ca0bc22b5` adds a device-inventory checkpoint. GPU Control accepted the source and prepared a T4 plan under its paid authorization requirement. No GPU measurement is inferred from preparation. The wheel was independently downloaded and matched SHA-256 `eb8641800d98ce40a22f479873f34b482e214a7e80349c63be51c3919845446e`. The [probe](source/nvml_probe.py) takes no model or data as input and cannot train a model.
4. Even successful enumeration of counters is only preliminary. Actual counter permissions, native CUDA TT compilation, paired output agreement, synchronization, device allocation, cache misses and DRAM traffic would still have to be measured. Do not run the inventory as if it were a registered GPU test.

## Native control guard

The [vendored upstream TT implementation](../ma-1066-ttrec-role-mirror/source/vendor/FBTT-Embedding/tt_embeddings_ops.py) forms a batch of `(offsets.numel() - 1) // num_tables`. A single table with one item per bag therefore needs N+1 offsets for N entries, including the exclusive end. The older MA-1066 runner passes N offsets. That code path was never established on this worker. Before using it on GPU, assert the shape and check all forward values at the test rank and embedding width against the paid reference. A CPU TT contraction does not validate a CUDA kernel.

The main CPU result branch restores the original project-level GPU Control files. The exact preflight manifest and lock remain available in [runs/device](runs/device) and in commit `30357f9c`. Nothing from the device-only preparation contributes a training or timing observation.
