# MA-1102 | Disjoint digit adaptation

Run with MA-1098 PyTorch and scikit-learn environment.

```bash
export PYTHONPATH=source:../ma-1098-base-spectrum/source OPENBLAS_NUM_THREADS=1
python source/cold.py development
python source/cold.py fresh
python -m unittest discover -s tests
```

UCI optical recognition of handwritten digits, Alpaydin and Kaynak. One parity MLP and six rank-two one-vs-rest second-layer updates use only digits 0–5. Compute the mean update SVD and uncentered principal span before splitting target images. The span control is a PA353 analogue. No evolving updates as in PA361. Adapt four independent classifiers on 64 images total, using all others from digits 6–9 for testing. Average balanced logistic loss in nats per task then seed.

All stages use 100 full batch Adam steps at .01 and float64. Source stages and basis extraction charged separately. Reusable bytes include the base, header and any necessary basis. The source adapters themselves are discarded. Cold loading includes matrix reconstruction. Warm forward covers four tasks with shared first layer and all test images, except the base runs once and broadcasts. Single-role linear MACs are 8256 per image. See FREEZE.md for precision and initialization.
