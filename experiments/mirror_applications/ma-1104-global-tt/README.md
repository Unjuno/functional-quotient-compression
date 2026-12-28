# MA-1104 | Global tensor train

Run in the CPU PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
python source/globaltt.py development
python source/globaltt.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits, Alpaydin and Kaynak. Each 8 by 8 image becomes four non-overlapping patches. Fit the parity classifier then freeze it. For each split adapt Q and V on four digit-pair tasks, with the other eight digits serving as negatives for each. Digits 8 and 9 always serve as negatives. Train on 1257 images and test on 540. Balanced BCE weights use training counts, evaluation averages positive and negative means equally. No target digit exclusion from parity pretraining.

PA355 inspires fixed-rank TT with axes task, layer, matrix, output and input. The rotation and gain use two extra scalars for each of 16 addresses before the output core. The PA368 analogue generates two length-16 vectors per address. Only one slot type per Q or V projection. See FREEZE.md for initializations.

CPU cold time includes model creation, deserialization and adapter assembly. Warm time covers all four decoded tasks, reporting task-image pairs per second. Linear and attention MACs per task-image exclude softmax, normalization, GELU and bias. The input embedding is shared across tasks. TT assembly at rank r takes 24r² MACs for task-layer-matrix selection plus 16 times (16r² + 256r) for output and input contractions. Each view adds 32 pair rotations. Training times exclude optimizer construction. All payloads include frozen weights, module state, header and learned coordinates.
