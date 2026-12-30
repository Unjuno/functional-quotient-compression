# C22 | History logit control

H — Both routed codes with 256 history beat joint and validation-selected history logit correction by .002 macro NLL each, trail oracle by <=.003 and add <=450 bytes over joint.

T — [1410011, 1410012, 1410013]. Strictly preceding 32 or 256 bytes. Three books, 256 windows each. Unlabeled frontier only.

| mode | bytes | macro NLL | routing accuracy | ms | Pareto |
|---|---:|---:|---:|---:|---|
| joint | 12776 | 2.390675 | none | 1.639 | True |
| joint-r256 | 13091 | 2.382023 | 85.98% | 1.907 | True |
| widepair-off | 12776 | 2.394626 | none | 1.619 | True |
| widepair-mean | 12803 | 2.394694 | none | 1.687 | False |
| wideprex-off | 12776 | 2.395752 | none | 1.691 | False |
| wideprex-mean | 12803 | 2.395506 | none | 1.697 | False |
| full | 38230 | 2.398026 | oracle | 1.598 | False |
| full-r32 | 38541 | 2.451318 | 63.76% | 2.517 | False |
| full-r256 | 38541 | 2.407089 | 85.98% | 2.521 | False |
| widepair@4 | 12851 | 2.381121 | oracle | 1.797 | False |
| widepair@4-r32 | 13162 | 2.390130 | 63.76% | 2.706 | False |
| widepair@4-r256 | 13162 | 2.382134 | 85.98% | 2.577 | False |
| wideprex@4 | 12851 | 2.384414 | oracle | 1.689 | False |
| wideprex@4-r32 | 13162 | 2.391614 | 63.76% | 2.709 | False |
| wideprex@4-r256 | 13162 | 2.385516 | 85.98% | 2.471 | False |

Validation-selected multipliers [0.25, 0.25, 0.25].

D — FAIL. 0/3 complete gates.

C — Extra context alone could explain a gain. Dispatch time is sensitive to group size.

U — Unseen books, mixed streams, native packed execution.
