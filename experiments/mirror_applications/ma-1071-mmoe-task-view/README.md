# MA-1071 — MMoE product × geography task address

**H — Hypothesis:** A factorized objective × region Mirror expert address can replace Cartesian task-specific MMoE gates/heads while preserving held-out region–objective pair quality at lower serialized bytes than native MMoE, and can beat a byte-matched simple gate/domain adapter.

**T — Work performed:** Prior-art PA343 checked. Read-only discovery checked the original MMoE paper landing page and public implementations. `drawbridge/keras-mmoe` is MIT and supplies a Census-Income demo; that is a generic two-task tabular benchmark, not a region/objective recommender and has no region×objective held-out split. PaddleRec is Apache-2.0 but no matching public task dataset was identified. No training or audit data were opened.

**D — NOT ESTABLISHED:** Evidence/data feasibility blocker. No experimental comparison was run.

**C — Strongest counter-hypothesis:** A public two-task Census benchmark could validate basic MMoE mechanics, but it cannot test the registered recommendation factorization or cross-pair generalization claim.

**U — Unconfirmed:** A licensed, reproducible multi-region/multi-objective recommendation dataset with enough observations per task pair; exact native MMoE protocol matching PA343; fresh held-out region×objective pairs.

Fact: the identified demo is Census-Income. Interpretation: it does not instantiate this candidate's task axes. Hypothesis: a recommender benchmark with those axes might permit a valid test.
