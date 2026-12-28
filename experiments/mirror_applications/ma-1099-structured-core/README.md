# MA-1099 | Structured cores and one-sided sharing

Use the MA-1098 environment (CPU PyTorch and scikit-learn). From this folder

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/core.py development
python source/core.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits, Alpaydin and Kaynak. For each stratified split of 1257 training and 540 test images, fit a 64-64-64-1 parity MLP and freeze it. Every task sees training images. Ten separate one-vs-rest balanced BCE losses vectorized over digits. Only the first six rank-four updates define the left and right singular bases via horizontal and vertical concatenation. Digits 6–9 contribute the test metrics. They are unseen by the basis fit. All exposed to parity training. The projected methods learn coefficients from labels. They receive no test-task oracle update.

Dense uses a learned 8 by 8 coefficient matrix inspired by PA351 and PA352. Diagonal learns eight signed gains. G8 adds one stage per side, four disjoint plane rotations each. G24 adds three stages per side with pair separations 1, 2 and 4. VeRA uses two seeded normal matrices, eight inner and 64 output scales. PA354 is contextual vector-bank prior art. Out fixes two left directions and learns private input factors. In reverses this. Each pays for a 64 by 2 shared basis and ten 128-scalar private factors.

The file includes a 512-byte header, float64 base, bases if needed, and codes for all ten tasks. Per-task bytes exclude shared state. Cold load includes decoding all updates. Warm time averages 20 forwards over ten tasks and 540 images using decoded deltas. A single task uses 8256 linear MACs per image, with 4096 shared across tasks in the joint forward. Dense and rotated cores take 36864 matrix MACs per task to assemble plus 48 scalar operations per plane rotation excluding trigonometry. Rank r takes 4096r MACs. Measure base, source, basis construction and fitting separately. Source timing charges the entire ten-task fit. Fit time includes the step 100 diagnostic.
