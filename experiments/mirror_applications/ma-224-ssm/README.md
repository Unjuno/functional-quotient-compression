# Spatial kernel views
Run PYTHONPATH=source python -m unittest discover -s tests then python source/conv.py development and python source/conv.py fresh with CPU PyTorch and NumPy.

Group Equivariant Convolutional Networks and Steerable CNNs motivate fixed C4 transformations. PA11 motivates per-role addresses. The additional index selects one quarter-turn per role and output channel. No equivariance guarantee is implied. Inputs are NCHW. PyTorch conv2d implements cross-correlation. Cache expands all filters once. Dynamic mode creates a temporary orbit and gathered kernels each call. Persistent cache bytes exclude temporary workspace and allocator overhead. Useful logical output bytes per second are not hardware traffic. Tied broadcasts one result. No optimizer updates.
Post-hoc randomized timing sensitivity check in timing.py and TIMING.txt uses independent aligned weights, 50 measured rounds. Original grouped timings are descriptive only.
