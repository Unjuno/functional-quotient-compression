# C37 | Confidence-matched control

Use C33 and C34 input files together in BOOKS. Export SET=A for unit tests and PYTHONPATH=source. Run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py. The runner sets SET internally for the two suites. A is Frankenstein, Holmes and Moby Dick. B is Alice, Pride and Tiny Shakespeare. Indices book0 through book2 follow those orders.

The top-two margin is computed from the shared integer scores before soft selection. Each book contributes equally to each quartile mean. Windows are ranked on the fixed held-out grid only for reporting. No cutoff is used to fit or select a model. Hard and soft share identical selectors and backbone. See C33 for compute accounting. Timings include selection and exclude diagnostic stratification. Results are paired within each suite. Do not compare raw NLL across suites.
Gate and mixture use the same validation grid and pay for two FP32 scalars. Gate only scales the top row after centering. GAT1 identifies this rule. The gate also pays for the softmax but avoids the dense weighted average.
