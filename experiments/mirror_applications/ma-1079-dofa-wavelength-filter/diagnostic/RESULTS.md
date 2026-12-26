# MA-1079 AM-01 · What caused the native accuracy drop?

**D · DESCRIPTIVE.** This intervention was specified after seeing the weak first panel. It cannot promote or change the primary NOT ESTABLISHED decision.

**H · Hypothesis.** At fixed sites, changing from the eight bands used for fitting to the assigned six bands reduces accuracy by at least five percentage points in each panel. A separate five-point miss for the original eight bands versus validation would implicate geographic or class mix as well.

**T · Facts.** Same frozen DOFA, three fixed ridge readouts and bandwise training statistics, with no gradient updates or refitting. Means over the three original probe seeds, using 400 validation images, 705 A images and 743 B images. Seven variants in each region. Time for the complete diagnostic was 520.33 seconds, partly overlapping primary verification. Each row charges the native payload and its 135–163 B instruction. No timing comparison across variants.

| Places | Training list | Validation list | A list | B list | A + image swap | A + filter swap | A + both swaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | .74833 | .56500 | .35083 | .46083 | .35583 | .47083 | .55750 |
| A | .68085 | .49645 | .28274 | .43026 | .34657 | .42600 | .49504 |
| B | .68865 | .54015 | .33961 | .40825 | .34948 | .46703 | .53701 |

For locations A, changing from the training list to list A costs 39.81 points (95% paired spatial interval 30.74–48.51). For B, changing to list B costs 28.04 points (19.52–36.28). At fixed eight bands the gaps to validation are 6.75 and 5.97 points. Spatial and class distributions differ between these samples.

In the A-list intervention, replace the 705 nm observation with 740 nm and/or the corresponding generated filter while retaining all other filters and bias. At A locations, image only adds 6.38 points, filter only adds 14.33, their interaction adds 0.52, and updating the other filters and bias adds 0.14. At B locations the corresponding changes are +0.99, +12.74, +6.01 and +0.31 points. These are percentage-point changes relative to the A list on each panel.

**Interpretation.** The fixed native readout is highly sensitive to the input list. The largest isolated effect in the local swap occurs when changing the filter on the same measured 705 nm image. The joint change with the measured 740 nm input is larger still. This makes it unsafe to attribute the original accuracy difference to a general compression advantage.

**C · Counter-hypothesis.** Eight bands also contain additional spectral information. A shift in normalized pixel intensities, loss of information, a frozen classifier fitted to one spectrum, missing-resolution context and geography can all contribute. The intervention measures sensitivity and cannot identify all causes of the drop.

**U · Unknowns.** No independent geographic replication or new sensor hardware. The mismatched-filter inputs are diagnostic counterfactuals. No claim of better spectral physics. The same three fitted probes are reused. See [the protocol](PROTOCOL.json), [full estimates](runs/SUMMARY.json) and [verification](VERIFICATION.json).
