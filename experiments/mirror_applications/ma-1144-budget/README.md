# MA-1144 | Online update budget

CPU PyTorch. Run here

```bash
export PYTHONPATH=source
python source/budget.py development
python -m unittest discover -s tests
python source/budget.py fresh
```

MA-1136 simulator and training on six source settings. Actor pretraining is shared. A single observer fit supplies each period per method. The controller receives the public reference, measured velocity and previous velocity changes and commands. No reset at a change. The shared control tick determines ring position. Recovery counts the start of the first five-sample window within tolerance in the first 40 observations after each change, assigning 40 for misses.

Per episode ring writes count two float32 entries per step. Context output counts logical observer results. Persistent cache writes count only results carried across ticks. They overlap with context output and must not be summed with it. Period one consumes outputs immediately. State excludes the public tick and simulator buffers. CPU policy time includes history packing, refresh, control and ring insertion. FLOPs cover observer linear layers at two operations per MAC. No energy counters available. Wall times do not measure energy.
