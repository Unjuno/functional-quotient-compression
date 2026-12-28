# MA-1139 | Frozen recurrent readout

CPU PyTorch. Run here

```bash
export PYTHONPATH=source
python source/recur.py development
python -m unittest discover -s tests
python source/recur.py fresh
```

MA-1138 wheel dynamics. Speed, wheel peripheral speed, previous torque request and current speed reference are the four inputs. A training-only teacher generates torque labels from physical parameters. At deployment the GRU updates every step without physics metadata. Adaptation training uses cached hidden states. Two predicted angles rotate two groups of six units before linear readout. Gain scales the same groups. FiLM predicts one global scale and offset. Zero reuses the trained View with rotation bypassed. Its adaptation time is bypass setup only.

State is 12 float32 units and the previous command. Bytes include a 128-byte header. MACs count linear maps only. Policy time is single-thread CPU time per world in a batch of 144. Post-switch error averages the first 20 steps following each dynamics switch. The command reversal occurs separately. Slip threshold is .35, failure threshold 5 and success requires final 20-step mean tracking error below .15.
