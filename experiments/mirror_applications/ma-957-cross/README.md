# MA-957 | Semantic filters crossed with C4

PA275 and PA276 supply exact steering. PA280 motivates separating known actions from learned task freedom. The model scores a single patch with the requested orientation of a canonical filter. Task index modulo four is held out as the test rotation. Three remaining rotations are seen per task. Plain ignores orientation. Rank baselines learn task coordinates and a basis. Mirror rotates adjacent row-major coefficient pairs independently per task before steering.

From this directory in a scratch copy with CPU PyTorch and NumPy run
`PYTHONPATH=source python -m unittest discover -s tests`,
`python source/cross.py development`, then `python source/cross.py fresh`.
A 96-byte header and raw float32 tensors form each payload. Wall time in microseconds per example includes canonical bank formation and steering on batches of 8192. Per batch the Mirror bank needs 256 angle pairs of sine/cosine and 1024 multiplies plus 512 additions. Gain uses 512 multiplies. All steered methods generate four orientations per task.
