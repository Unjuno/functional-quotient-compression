# Bootstrap ensembles
Run PYTHONPATH=source python -m unittest discover -s tests then python source/distill.py development and python source/distill.py fresh with CPU PyTorch, SciPy and NumPy.

PA09 motivates shared trunks and private heads. PA10 concerns joint token sampling, outside this classification test. Deep ensembles motivate separate fits. A fixed resample per member supplies hard labels. Two single fits sample the original pool. AUROC positives are teacher argmax errors. Rank uses rank-one residuals. Mirror rotates adjacent logits. Gain scales pairs and temp scales all logits per view. Single predictions broadcast for member KL. JS measures member divergence from their mean. ECE compares confidence with teacher probability on the predicted class, not observed labels.

Each masked student omits its own four-feature block before the shared network. The deterministic masks require only the method tag. The header stores the exit policy. Adaptive outputs are scored as a single aggregate. JS and confidence allocate two more passes to half the batch. Timings include selection and indexing. Dense MACs count executed rows.
Training excludes teacher generation. Dense forward MACs exclude elementwise work, softmax and backward. Warm timing includes softmax and mean aggregation over 2048 test cases. Fixed updates and synthetic teachers only.
