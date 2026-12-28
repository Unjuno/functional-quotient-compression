# MA-1138 | Traction control

CPU PyTorch. From here run

```bash
export PYTHONPATH=source
python source/wheel.py development
python -m unittest discover -s tests
python source/wheel.py fresh
```

Unit body mass, equivalent wheel inertia .25. Contact force is stiffness times slip velocity capped at terrain traction modulated by a 22 percent sinusoid. The policy sees commanded direction and eight causal triples of measured speed, peripheral speed and applied command request. Physical labels supervise training only. The simulator delays command execution by one step in a random subset of worlds.

View splits the 16 hidden outputs between stiffness and traction regressors. RMA analogue uses both full heads. Joint classifiers predict a mixture over the six source profiles. Contrast adds normalized class prototype cross entropy during training only. Fixed and feedback require current measurements only. All controls except pure feedback use the same drive law. History bytes count extra temporal state. The 128-byte header and all inference buffers are charged. MACs exclude activations and scalar control arithmetic. Policy time is single-thread CPU time per world with 144 batched worlds. Recovery uses the first qualifying window start and caps misses at 2 seconds. Success and slip are separate outcomes.
