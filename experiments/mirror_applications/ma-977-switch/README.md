# MA-977 | PA286 and PA295 switch schedules

Use NumPy and PYTHONPATH=source in a scratch checkout. Run
`python -m unittest discover -s tests`, `python source/switch.py development`, `python source/switch.py fresh`.

One cyclic schedule of 32 tasks, random order. Delta repeats support indices per task. Mirror stores support once and fixed words once. Both use the same decoded phase controls as full. Each payload contains the schedule. CPU time measures batch decoding and write counting per transition. Quality compares ideal 28-cell matrices to quantized ones.

For w writes and d vectors the assumed cycle time is settling plus 10 ns times (w+d). Energy is 10 mW times cycle time plus 50 pJ per write and 56 pJ per vector for eight input DACs and eight output ADCs. Dwell90 is the ceiling of nine times switch duration divided by vector time. No controller compute or external memory traffic in this resident model.
