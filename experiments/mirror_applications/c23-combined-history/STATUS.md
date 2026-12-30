# C23 | Combined history

H — Combined routed Q4 gain plus logit correction beats both gain alone and corrected joint by .002 macro NLL each with <=80 bytes over corrected joint. Input vector combination secondary.

T — [1420011, 1420012, 1420013]. Strictly preceding 32 or 256 bytes. Three books, 256 windows each. Unlabeled frontier only.

| mode | bytes | macro NLL | routing accuracy | ms | Pareto |
|---|---:|---:|---:|---:|---|
| joint | 12776 | 2.366751 | none | 1.659 | True |
| joint-r256 | 13091 | 2.357399 | 87.11% | 1.874 | True |
| widepair-off | 12776 | 2.371212 | none | 1.661 | False |
| widepair-mean | 12803 | 2.370198 | none | 1.816 | False |
| wideprex-off | 12776 | 2.369653 | none | 1.690 | False |
| wideprex-mean | 12803 | 2.370166 | none | 1.746 | False |
| full | 38230 | 2.371702 | oracle | 1.688 | False |
| full-r32 | 38541 | 2.426862 | 66.36% | 2.609 | False |
| full-r256 | 38541 | 2.381609 | 87.11% | 2.411 | False |
| widepair@4 | 12851 | 2.358932 | oracle | 1.846 | False |
| widepair@4-r32 | 13162 | 2.366708 | 66.36% | 2.859 | False |
| widepair@4-r256 | 13162 | 2.360124 | 87.11% | 2.559 | False |
| wideprex@4 | 12851 | 2.359145 | oracle | 1.700 | False |
| wideprex@4-r32 | 13162 | 2.365753 | 66.36% | 2.651 | False |
| wideprex@4-r256 | 13162 | 2.360392 | 87.11% | 2.406 | False |
| widepair@4-r256+log | 13166 | 2.353563 | 87.11% | 2.683 | True |
| wideprex@4-r256+log | 13166 | 2.354593 | 87.11% | 2.467 | True |

Validation-selected multipliers [('joint-r256', 0.25), ('widepair@4-r256+log', 0.25), ('wideprex@4-r256+log', 0.25), ('joint-r256', 0.25), ('widepair@4-r256+log', 0.25), ('wideprex@4-r256+log', 0.25), ('joint-r256', 0.25), ('widepair@4-r256+log', 0.25), ('wideprex@4-r256+log', 0.25)].

D — PROMISING. 3/3 complete gates.

C — Extra context alone could explain a gain. Dispatch time is sensitive to group size.

U — Unseen books, mixed streams, native packed execution.
