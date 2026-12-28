# MA-017
H Learn nine then retain three improves on direct three with fewer bytes than nine.
T 17011–13 aligned MSE pruning .001017, row .001449, fixed .001827, tie .002693 and nine .000968. All rotation arms 18824 B. Mean pruning train 2.315 s vs nine 2.165. Private MSE .03235 vs full .003528.
D FAIL on actual storage. The quality advantage over fixed truncation does not justify discarding six angles in this format.
C Six fewer fp32 scalars remove only 24 raw bytes. Tensor archive alignment can absorb that difference. Calibration provides extra data vs row.
U Larger banks and packed deployment formats.
