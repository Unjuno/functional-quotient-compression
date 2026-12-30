# C46 | Low norm replication

Use C33 and C34 input files together in BOOKS. Export PYTHONPATH=source. Run python -m unittest discover -s tests, python source/run.py development, python source/run.py fresh and python source/check.py. The six books are Frankenstein, Holmes, Moby Dick, Alice, Pride and Tiny Shakespeare in that order. Fixed disjoint target blocks from the last tenth are scored with equal book weights.

All arms share one C37-style joint backbone. The router sees 256 preceding bytes. Soft selection takes the probability-weighted mean of centered log frequencies. Each candidate selects its multiplier and temperature using validation NLL.  Training time includes the search. Each row includes the pooled log frequencies needed for selection and prediction, so membership lists are provenance only. The UNI2 header pays for two floats, three uint16 values and the four-byte tag. All decoded tables use signed int8.  No label is supplied to any arm.

With D rows and V vocabulary items, routing sums 256D scores per window and soft selection adds a D-way softmax and DV MACs. FP32 CPU timing includes correction but excludes loading. Five warmups precede 51 rotating calls on mixed text batches. B32 is primary. Independent function capacity and unseen books remain untested.
Q4S1 uses the same 18-byte header. Before quantization, column centering subtracts a common routing offset and leaves centered output vectors invariant. Each pair of consecutive row-major residual indices occupies one byte, low nibble first. The fixed scale of 0.25 is implied by the format tag. Decode once before inference and run the same computation as soft6.
MIX1 spends one mask bit per alphabet entry, then column-major unsigned offset codes with the signed midpoint subtracted on load. For 118 columns the 49 high-precision columns and 69 low-precision columns require 2712 bits, plus 118 mask bits and two padding bits. All selectors decode to the same INT8 layout. 
Weighted maximizes the training-count-weighted reduction in squared error over centered six-row log scores. This minimizes that proxy under the fixed bit mask budget. Inference requires only MIX1 bytes. The NLL comparison tests whether proxy improvement transfers to predictions.

NORM, INVR and STAT omit the low V mask bits and final padding. Recover ranks from the paid INT8 embedding or vocabulary on load. All other computation follows C44.
Primary arm fixed after C45 exploratory contrast. New training seeds reuse the same six books. Loading time comparisons may include order effects.
