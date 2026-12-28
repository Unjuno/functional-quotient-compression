# MA-958 | PA294 latent consistency proxy

A shared tanh layer and task-specific linear heads predict Bernoulli labels. All training arms evaluate both signs of coordinate zero. Plain omits the consistency penalty. Free penalizes hidden differences but retains single-view prediction. Even averages the two representations. Skip adds a scalar times raw coordinate zero to even. Mirror applies a task scalar to the odd response under the same head. Private gives the odd component a separate head per task.

From a scratch copy with PyTorch and NumPy run
`PYTHONPATH=source python -m unittest discover -s tests`,
`python source/latent.py development`, then `python source/latent.py fresh`.
The payload uses a 64-byte method header selecting fixed shapes plus raw float32 arrays. ECE pools positive-class probabilities across tasks in ten bins. CPU time per example includes sigmoid for batches of 16384. MAC counts cover linear maps and scalar skips, excluding nonlinearities and averaging.
