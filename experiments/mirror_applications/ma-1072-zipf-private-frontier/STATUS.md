# MA-1072 · AM-02 FAIL

**H · Hypothesis.** Spend private item bytes on tail utility, and improve AUC by .005 over matched and allocation controls while retaining storage, loss and speed.

**T · Facts.** ML-32M two disjoint user/time panels. Two development and three fresh seeds per panel. All 798 audit models replay, including 126 private settings and seven baseline configurations per seed and panel. The chosen rotation serves about one in five tail events.

**D · Interpretation.** FAIL. No seed clears the matched AUC gate or the tolerance to full-table loss. A single bias costs 55,975 B vs rotation 113,321 B and improves mean tail AUC, CPU QPS and logloss in both panels.

**C · Alternative.** Parts of the overall loss gap to full tables may reflect how DHE handles unseen user IDs. A paid mean fallback helps substantially in post hoc analysis. A [separate C/D confirmation](confirmation/RESULTS.md) meets the simple fallback gate. The full/prior and matched item rotation claims fail.

**U · Open.** The original ML-1M pilot is retired. No GPU, production or capacity inference. [Results](RESULTS.md), [primary verification](VERIFICATION.json) and [secondary checks](SUPPLEMENT_VERIFICATION.json).
