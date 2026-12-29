# Task-conditioned low-rank residuals
PA04 and PA05 motivate generated weights. Here an unrestricted tanh MLP emits all 128 factor entries per task from a two-value embedding. The paired gain and rotation alternatives use the same code dimension on shared factors. The teacher mixes four latent channels without assuming a rotation. Independent teachers test the shared subspace limit. Evaluate residuals only, omitting the common identity addition. Batch latency includes generation once per task for 128 inputs. Dense MACs omit biases and nonlinear operations. Training time includes teacher products and step 50 scoring.

Run PYTHONPATH=source python source/bench.py development then fresh using CPU PyTorch 2.6. This screen does not test live input conditioning or model scale.
