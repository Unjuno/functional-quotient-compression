# C21 | Unknown book selection

H — Both 256-byte unigram routed codes beat joint and their own pooled control by .002 macro NLL, trail oracle by <=.003, achieve >=70% routing accuracy and add <=450 bytes vs joint.

T — [1400011, 1400012, 1400013]. Strictly preceding 32 or 256 bytes. Three books, 256 windows each. Unlabeled frontier only.

| mode | bytes | macro NLL | routing accuracy | ms | Pareto |
|---|---:|---:|---:|---:|---|
| joint | 12776 | 2.369746 | none | 1.722 | True |
| widepair-off | 12776 | 2.371933 | none | 2.028 | False |
| widepair-mean | 12803 | 2.372388 | none | 1.924 | False |
| wideprex-off | 12776 | 2.376537 | none | 1.872 | False |
| wideprex-mean | 12803 | 2.375879 | none | 1.987 | False |
| full | 38230 | 2.363538 | oracle | 1.970 | False |
| full-r32 | 38541 | 2.411982 | 64.54% | 2.825 | False |
| full-r256 | 38541 | 2.374847 | 86.81% | 2.450 | False |
| widepair@4 | 12851 | 2.362787 | oracle | 1.836 | False |
| widepair@4-r32 | 13162 | 2.370030 | 64.54% | 3.075 | False |
| widepair@4-r256 | 13162 | 2.364283 | 86.81% | 2.784 | True |
| wideprex@4 | 12851 | 2.364627 | oracle | 1.761 | False |
| wideprex@4-r32 | 13162 | 2.371466 | 64.54% | 2.877 | False |
| wideprex@4-r256 | 13162 | 2.365995 | 86.81% | 2.536 | True |

D — PROMISING. 2/3 complete gates.

C — Extra context alone could explain a gain. Dispatch time is sensitive to group size.

U — Unseen books, mixed streams, native packed execution.
