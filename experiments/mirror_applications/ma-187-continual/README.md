# Sequential adaptation
Run PYTHONPATH=source python -m unittest discover -s tests then python source/train.py development and python source/train.py fresh with CPU PyTorch and NumPy.

PA05 and PA06 motivate generated low-rank modulation. The generated control multiplies two fixed seeded rank-one components by task coefficients. LoRA trains both factors per task. Known task ID selects private state. Shared full controls overwrite the same weight with or without Adam state carry. Private full stores only final task maps. Rotation and gains start at identity. All training is sequential without rehearsal.

NMSE uses held-out inputs. Initial means immediately after learning each task. Signed forgetting excludes the newest task. Optimizer bytes count live Adam tensors, separately from actual model bytes. Per-task bytes amortize the whole payload. Dense forward MACs exclude elementwise transforms, backward and optimizer work. Training times include backward and optimizer steps. Warm inference measures four batches of 512. Seeded basis reconstruction excluded. No capacity or task discovery claim.
