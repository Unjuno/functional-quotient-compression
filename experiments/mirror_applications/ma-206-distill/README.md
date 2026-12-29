# Soft teacher distillation
Run PYTHONPATH=source python -m unittest discover -s tests then python source/distill.py development and python source/distill.py fresh with CPU PyTorch and NumPy.

PA09 motivates shared trunks and private heads. PA10 concerns joint token sampling, outside this classification test. Soft targets follow Hinton et al. (1503.02531) at unit temperature. The single student fits average probabilities. Independent students see the same batches with separate weights. Rank uses rank-one residuals. Mirror rotates adjacent logits. Gain scales pairs and temp scales all logits per view. Single predictions broadcast for member KL. JS measures member divergence from their mean. ECE compares confidence with teacher probability on the predicted class, not observed labels.

Training excludes teacher generation. Dense forward MACs exclude elementwise work, softmax and backward. Warm timing includes softmax and mean aggregation over 2048 test cases. Fixed updates and synthetic teachers only.
