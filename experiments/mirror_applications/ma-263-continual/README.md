# Continual skill slots
PA17 motivates per-task row and column gains. PA30 motivates asking which state can remain shared. Unlike task discovery this experiment provides the task index. Each task resets Adam so previous slots have zero gradient and no momentum. Identity initialization matches across arms. Bias adds the same number of private floats as pair rotations. Training elapsed includes scoring. The six by six error matrix indexes training stage then evaluation task. Positive backward transfer and forgetting use separate one-sided averages. MAC counts omit modulation, included in wall time.

Run PYTHONPATH=source python source/bench.py development then fresh with PyTorch CPU.

## Gate audit
The 30% byte cap was infeasible at the locked dimensions. The header and 256 shared plus 288 private floats require 2304 B versus 6272 B independent (36.7%). The aligned NMSE alone also fails the locked quality rule on average, with zero paired wins. Retain the original protocol. Future comparisons should check serialized size before preregistration and isolate backbone drift using a frozen-backbone arm.
