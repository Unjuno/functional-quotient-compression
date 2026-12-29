# Continual skill slots
PA17 motivates per-task row and column gains. PA30 motivates asking which state can remain shared. Unlike task discovery this experiment provides the task index. Each task resets Adam so previous slots have zero gradient and no momentum. Identity initialization matches across arms. Bias adds the same number of private floats as pair rotations. Training elapsed includes scoring. The six by six error matrix indexes training stage then evaluation task. Positive backward transfer and forgetting use separate one-sided averages. MAC counts omit modulation, included in wall time.

Run PYTHONPATH=source python source/bench.py development then fresh with PyTorch CPU.
