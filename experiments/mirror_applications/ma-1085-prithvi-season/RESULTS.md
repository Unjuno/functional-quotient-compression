# MA-1085 • FAIL

## H — Hypothesis
Quarter and sensor rotations improve held-region, held-year site macro F1 by .02 over the strongest comparator with less storage than private heads.

## T — Facts
PA348. Protocol c14309a8 and freeze f4936ac6. Frozen Prithvi EO 2 tiny TL. Tower GPP above training median. 303 training records at 16 sites from 2018, 2019 and 2021. Evaluation on 159 observations from 11 separate 2020 sites in four excluded UTM zones (35 Landsat, 124 Sentinel). All eight roles present. Seeds 85,185,285. All 9 methods in RESULTS_CORE.csv. No masked crop pixels. Native .54937 vs majority .13096. View .54109, gate .54295, bias .55674, rank three .58007, private .50996, wrong .55886. View won 4/11 sites against rank three.

Encoder 23,153,568 serialized bytes including metadata. View and gate each add 5,072 bytes vs 5,200 rank three, 8,116 private and 2,704 native. Frozen encoder took .133 seconds for 159 observations after warmup (10 tokens each, 12 blocks). CPU single-thread head times per batch averaged over 200 calls and three seeds were .315 ms View vs .065 ms rank three. File I/O excluded. Full batch optimization used 100 updates per fit.

## D — Interpretation
FAIL. No incremental decision benefit from adding sensor to quarter rotations. All 477 decisions matched quarter alone despite logit differences up to .640. The native linear baseline was cheaper, faster in the head and scored higher. No evidence that eight addresses supply eight independently useful functions.

## C — Counter-hypothesis
A low-rank additive change to the decision vector may be more useful than norm-preserving pair rotations. Sensor imbalance and margins may mask changes. The wrong-address result also weakens an interpretation based on semantic routing. These comparisons do not identify a causal mechanism.

## U — Unresolved
Single frame with native time and location, one geographic partition, threshold proxy, no segmentation, controlled cloud corruption, missing-band robustness, sequence modeling or convergence claim. Tower seasons and platform availability are confounded. This is a separate mechanism from MA-1084 decoder-table reconstruction.
