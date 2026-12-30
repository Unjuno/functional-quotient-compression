# MA-559

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

Train nested FFNs with equal MSE weight on the shared prefix and full output for 400 full-batch steps. Both predict the same teacher. All inputs Gaussian. The teacher uses 16 shared neurons with per-task gains and four private neurons. Stress instead shares all 20 neurons with gains. Separate worlds per condition from the same seed. All sizes evaluated on 512 new inputs per task. No task transfer.

Nested uses task input offsets. Gain and wide use task-specific neuron gains. Mirror and one use gains on shared units and select task-specific outer units. Private duplicates the entire FFN. Wide and mirror each store 48 physical neurons. Timings cover all eight tasks, excluding load. MAC per example counts matrix products. Additional gain multiplies equal the number of active gain-modulated neurons. One payload supports both widths.
