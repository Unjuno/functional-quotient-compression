# MA-1081 AM-01 · Sen1Floods11 · NOT ESTABLISHED

## H · Hypothesis

A sensor-specific gain on local contrast should beat the best simple control by .005 mIoU at held sampling ratios for both sensors, preserve known conditions, and use at most 55% of the private readout bytes. A same-size direct filter tests whether the product form adds useful behavior.

## T · Facts

The [preregistered](PROTOCOL.json) event split uses Ghana, India, Paraguay and Somalia for training, Spain and Nigeria for development, then Bolivia, Pakistan, Sri Lanka and USA for testing. Each test event contributed 15 locations. Downstream training used S1 and S2 at ratios 1 and 3. Held ratios 2 and 4 use simulated coarsening. Development selected 16 epochs, 128 updates and 4,096 image exposures per fitted model. Three seeds 1081121–1081123 generated 45 paid policies before [freezing](FREEZE.json) at c84d2682. The 360 rows use the same paired geographic sample.

| Held ratios | Native | View | Linear | Direct | Zero | Private |
|---|---:|---:|---:|---:|---:|---:|
| S1 mIoU | .47237 | .46131 | .47070 | .46416 | .47808 | .52890 |
| S1 water IoU | .03681 | .01354 | .03742 | .02001 | .04882 | .14468 |
| S2 mIoU | .85454 | .86124 | .86574 | .85411 | .85288 | .84828 |
| S2 water IoU | .73558 | .74763 | .75620 | .73473 | .73269 | .72380 |

Compared with the direct filter, View loses .002845 on S1 and gains .007123 on S2. These directions persist under all four single-event omissions. The S2 gap to linear is −.004500 with a paired 95% bootstrap interval [−.016039, .006415] conditional on these events. Linear costs 18,812 B. View and direct each cost 18,852 B. Private costs 24,984 B. View saves 6,132 B on 393,450,464 B total private deployment, about .00156%. Full median CPU times per four images were 1,306 and 1,438 ms for View at ratio 4. Principal MACs per image are 29.860G for both instruments plus 10,618,368 local operations. See [all methods](TABLES.md) and [timing dispersion](LATENCY.csv).

## D · Decision and interpretation

**NOT ESTABLISHED.** S1 native mIoU missed .50 on both panels and its held water IoU missed .10. Geographic separation, event coverage and class counts passed. The joint support condition precludes a positive or negative quality decision. Independently, the View head is 75.46% of private and misses the size target. Neither sensor clears the simple-control margin. S2 alone cannot change the joint decision.

## C · Counter-hypothesis

A product parameterization changes learning dynamics within an ordinary linear contrast family. Folding yielded zero changed classifications over 829,440 positions, maximum logit discrepancy 2.39e−6. Inverting direct coefficients had no nonrepresentable columns and a maximum logit error of 3.56e−15 or less in double precision. Coefficients reached 2,655 in magnitude, so this is no guarantee of numerical conditioning. The observed S2 gain against direct also appears with a cheaper linear control.

## U · Unresolved

The S1 private head raises water IoU substantially. This does not establish a minimum private budget. Sensor calibration, label imbalance, weather, single-date inputs and event shift remain possible causes. Two scene types and four events do not establish general satellite transfer. No event was removed from the primary result.

## Verification provenance

The original replay looked for flood.st under the parent scratch directory. It stopped before checking the flood export. The [replay entry point](../reporting/verify_am01.py) passes the AM-01 directory at the two verifier-only load sites. It leaves the frozen source, tensors, model calls, comparisons, metrics and decisions unchanged. From this directory use the environment in README.md and run the following.

```sh
PYTHONPATH=source:../source python -B ../reporting/verify_am01.py rebuild all
PYTHONPATH=source:../source python -B ../reporting/verify_am01.py check_flood
```
