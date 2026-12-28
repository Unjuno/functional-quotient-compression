# MA-1109 | NOT ESTABLISHED

## H · Hypothesis
Eight prompt-conditioned gains preserve held pair NLL within .02 of factor and dense generation, beat FiLM and direct by .01 and wrong prompts by .05, with fewer bytes than factor generation.

## T · Facts
Seeds 110901–110903. Train 35 and test ten combinations of familiar digit words. Means across seeds. Generation time is microseconds per ten prompts, warm time milliseconds per 5400 evaluations.

|Method|Balanced NLL|Accuracy|Bytes|Generation|Warm|
|---|---:|---:|---:|---:|---:|
|Factor|.68805|.69390|52772|185|4.664|
|Direct|1.48700|.62465|47844|143|3.646|
|FiLM|.68672|.54294|44068|87|2.879|
|Dense|.61644|.64870|43812|193|7.705|
|View|.67771|.55442|40004|295|6.206|
|Wrong|.79982|.46834|40004|253|5.874|

## D · Interpretation
NOT ESTABLISHED. Factor accuracy misses the .70 floor. View saves 12768 bytes against factors but loses .06127 NLL against dense. Wrong prompts hurt, giving evidence of prompt dependence. FiLM is within .01 of View. No speed gain established.

## C · Counter-hypothesis
The constrained decoder may discard interactions needed to compose two concepts. Mean pooling and short optimization also constrain the strong factor control. Better calibration may reduce NLL without improving accuracy.

## U · Limits
No unseen words or free-form descriptions. No LLM or production speed claim. Images recur across prompts. No tuning after evaluation.
