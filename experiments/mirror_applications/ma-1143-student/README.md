# MA-1143 | Causal torque student

Use CPU PyTorch.

```bash
export PYTHONPATH=source
python source/student.py development
python -m unittest discover -s tests
python source/student.py fresh
```

On the MA-1138 wheel, the controller receives only eight observed speed pairs with command history and the current reference. All networks use 16 hidden units. Direct predicts torque, context regresses stiffness and traction, action learns the two coordinates via torque imitation, View adds normalized context loss. The privileged reference uses true contact parameters and does not participate in student storage comparisons. Positive gap means lower student return. This teacher is a heuristic, so it need not give a mathematical upper bound.

Bytes cover the complete deployed float32 state and 128-byte header. The history buffer is separate. MACs cover linear transforms. CPU timing averages over batched simulation. Training is shared across two inertia evaluations per seed. Metrics weight both conditions equally.
