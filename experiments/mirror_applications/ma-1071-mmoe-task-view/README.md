# MA-1071 · Can gate coordinates transfer across restaurant regions?

**H · Hypothesis.** Replace a bank of six observed region-specific MMoE gates and towers with three objective gates, three towers and 18 coordinates. The new model must improve held-cell losses over simple controls, preserve each facet's quality, and meet cost thresholds. The full [protocol](PROTOCOL.json) defines eligibility and all gates.

**Mirror insertion.** A region and a task each select three angles. After centering the six pre-softmax gate logits, rotate disjoint pairs by task and then rotate the shifted pairs by region. The two stages generally do not commute. They change how a shared set of six experts is read. **No** extra expert weights or privately trained hidden-cell gates. Parameter savings against the six-pair model come from collapsing the gate and tower banks. [PA343](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) already shares the expert pool. A three-gate model also already accepts a region input, making this a direct test of the incremental coordinate.

**T · Design.** Use UCI [Restaurant & consumer data](https://doi.org/10.24432/C5DP41), Rafael Ponce Medellín and Juan Gabriel González Serna, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The three labels are top scores for overall experience, food and service. We derive three separated latitude bands from the restaurant metadata. The split unit is an interaction. Train the primary methods on two facets per region. Evaluate on new interactions with one untrained facet per region. Compare to native three-task gates, uniform mixtures, six pair-specific gates with an explicit cold fallback, bias, paired gain, rank-one residual, and two separately labeled references with access to every task on training events. No rating is an input. The data have no usable timestamps.

**D · Decision.** See [STATUS.md](STATUS.md).

**C · Alternative.** A regional gate bias may already capture local shifts. Native gates see a one-hot region and can implement such a bias directly. Sharing all regional parameters may have lower variance in small cells.

**U · Scope.** A held facet in a known region differs from generalization to a new region or new users. All three ratings share a respondent. Neither five initializations nor nine query addresses establish independent environments or capacity.

## Provenance

The [original feasibility report](initial_feasibility/STATUS.md) covered a Census-Income implementation. AM-01 uses real restaurant interactions in place of that demo and retains the original protocol. The pinned UCI archive stays outside Git. Paid inputs include the item dictionary and the encoder, in addition to every model weight and the schema. Context is provided at request time. The experiment stores only hashes and aggregate statistics in version control.
