# Sequential adaptation under shared drift
Run PYTHONPATH=source python -m unittest discover -s tests then python source/train.py development and python source/train.py fresh with PyTorch CPU and NumPy.

PA05 and PA06 motivate the seeded rank-two generator with trainable diagonal. Private rank-two LoRA learns both factors. Full controls include Adam reset, state carry, replay with reset and private weights. Joint updates the current angles and shared map. Replay adds old samples through frozen old angles. Lock fixes the shared map after the first task. Known task ID selects private state. All start from the same perturbed map.

Initial scores are acquisition errors. Forgetting averages signed final minus initial NMSE for tasks one through three. Model bytes use serialized fp32 inference state. Replay bytes count the largest retained example array in task order. Adam bytes count final active tensors. Dense forward MACs omit elementwise transforms and backward work. Timed training includes backward, Adam and replay sampling. Warm inference covers four batches of 512. Fixed updates only.
