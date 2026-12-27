# MA-1096 | FAIL

## H · Hypothesis
Eight shared singular direction pairs and diagonal task codes retain held digit recognition within two points of independent rank four and beat the source principal span by one point, invariant under factor gauge.

## T · Facts
Seeds 109601–109603. Frozen parity MLP per seed, 1257 training and 540 test images. Ten independent fits, six source adapters and four tasks held from basis construction. See README.md for compute and measurement. Mean over held tasks then seeds. Bytes include all ten roles.

|Method|Balanced accuracy|Relative delta error|Agreement with native|Bytes|CPU ms|
|---|---:|---:|---:|---:|---:|
|Base|.50307|1|.56142|69256|1.84|
|Native rank 4|.83073|0|1|110656|1.73|
|Trained rank 1|.76811|.70868|.82485|79936|1.59|
|Truncated 1|.79639|.16186|.89383|79936|1.72|
|Truncated 2|.83056|.01247|.99907|90176|1.63|
|Principal span|.51101|.94514|.58457|266752|1.56|
|View|.50393|.97781|.58056|78716|1.53|
|Dense core|.58027|1.01630|.63164|83196|1.59|

Zero prediction flips under gauge. Max measured drift 2.45e-13. Mean output projector overlap .4740 and input .1363. Development seed 96 native .7323 below floor. No settings changed.

## D · Interpretation
FAIL. Fresh native clears the .80 mean floor. View saves 28.9% but loses 32.68 points and misses both quality gates. Post-training rank two saves 18.5% with a .017 point mean loss. This supports private low-rank storage in this panel. Small latency differences lack independent timing replication.

## C · Counter-hypothesis
A fixed Adam step size may disadvantage the source coordinates. Dense coefficients recover some utility. The low input overlap suggests a task-specific input space, though unweighted projectors include weak directions.

## U · Limits
No convergence, writer holdout, language-model transfer or universal private-rank bound. Truncation requires full training. The basis is held out by digit task, the parity pretraining sees examples from every training digit. Gauge invariance alone cannot establish useful sharing.
