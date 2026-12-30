# MA-563

CPU PyTorch and NumPy. Run PYTHONPATH=source python -m unittest discover -s tests then python source/bench.py development and fresh in a scratch copy.

The synthetic teacher uses shared nested matrices with task-specific gains. Stress removes width heterogeneity. Train each elastic model at both widths on every update. Fixed controls train one width per update, so update budgets match but training FLOPs differ. Validation assigns four expensive slots by estimated error reduction. Arch uses only width. Bias adds task input offsets. Mirror applies task gains. Random repeats the same gain training but assigns width without validation. Match is agreement with teacher width, or -1 where undefined.

Store one packed byte of assignments across eight tasks and only the active task gains. Runtime expands to padded gains on load. Timing includes dispatch and reassembly for 4096 inputs but excludes load. MAC per input covers matrices. Gain multiplies reported separately. No hardware latency claim beyond CPU batches.
