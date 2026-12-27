# Shared structure and independent roles

## Question and scope

How often does the gap to a reference worsen when a generator breaks the shared structure? This retrospective convenience sample includes 46 synthetic studies with two comparable conditions, including 16 FAIL decisions. Selection was after results were known. The reference and secondary comparator were chosen manually for their role in each study. The latter can itself be a View or an ablation. Neither comparator is guaranteed to be the strongest. The original gates and ledger decisions stand.

## Observations

Across 45 studies with 141 paired world identifiers, the mean within-study disadvantage grew in 43 when switching to independent or unrelated functions. The signs hold at absolute tolerances of 1e−9, 1e−6 and 1e−3 in each metric's units. The two exceptions also miss their references in both conditions. MA-048 attention MSE gaps shrink from .01482 to .00630 and MA-248 token NLL gaps from .21234 to .19618. In both, the reference deteriorates more than the proposed method.

In 39 studies the proposed method is on the reported bytes and quality frontier in **every** aligned world. This count falls to 25 on independent functions. Pareto membership permits a large quality loss for a very small byte saving. For MA-014, 6,372 B versus 18,289 B comes with aligned MSE .000035 versus .000077 and independent MSE .005995 versus .000082. The aligned median throughput ratio is .515. MA-312 uses 1,600 B versus 33,024 B, but normalized MSE on unrelated tasks rises to .310 against a near-zero reference.

## Interpretation and limits

Structure is a useful test condition for these mechanisms. A planted generator may favor the proposed parameterization. The stress generator can also change difficulty and the reference's fit. The counts do not establish causal attribution, independent capacity, a population success rate, or a ranking across tasks. Whole-model storage, incremental storage and decoder preparation differ between studies. A practical follow-up is to test private residuals at fixed serialized budgets on natural distributions.

## Reproduction

Set ARCHIVE to a local bare Git archive containing the commits in the parent PINS.csv. Run `python -B verify.py` with assertions enabled. This rebuilds both tables from the historical blobs and independently checks contrast signs, frontiers and totals. It does not retrain models. SUMMARY.csv includes commit, folder, table and Git blob for each study. DESIGN.csv records the studied objects in Japanese.

* Use the first pinned variant. MA-258 and MA-312 use FRESH_RESULTS.csv at that revision because RESULTS_CORE.csv contains development seeds. MA-272 and MA-273 use corrected tables. MA-325 is one pair of published aggregates, excluded from the 45-study counts.
* Follow fresh labels or designated seed ranges in paired.py. MA-008 has duplicated fresh rows. Check equality except elapsed times and rates, using their median rate. Average MA-111's four role KL values at stage 3 and omit the exact teacher. Use stage 4 for MA-186 and the 64-example budget for MA-189. MA-156 uses activation MSE. MA-248 reports model bytes only, excluding per-packet traffic.
* The signed gap is proposal minus reference for errors and the reverse for accuracy and MRR. Delta is the mean independent gap minus aligned gap for that study. World identifiers indicate matched reporting units. No independence assumption or pooled significance test is made. Positive counts use 1e−9. Byte summaries are medians of reported serialized lengths. Rates are median paired ratios of reported throughput or reciprocal latency, blank when unavailable. Timing windows may omit reconstruction. No rate enters the frontier.
* In each world and condition compare all reported methods at exact published precision. A method is dominated when another uses no more bytes, has no worse quality and strictly improves at least one. OBSERVATIONS.csv preserves the dominators and all underlying scores.
