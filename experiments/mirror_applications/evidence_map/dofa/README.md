# Paired DOFA deployment map

[Japanese interactive comparison](DOFA.html) · [Joint points and dominance relations](FRONTIER.csv) · [Input digests](CHECK.json)

This view is descriptive. It has no effect on study gates or the registry. Each row represents a fully paid FP32 bundle across two configurations in one checked test. No weights, hyperparameters, lists or thresholds were chosen for the primary studies using this view.

## Inputs

| Panel | Responses | Inclusion |
|---|---|---|
| [MA-1079 matched](../../ma-1079-dofa-wavelength-filter/matched/RESULTS.md) | C and D accuracy across 461 and 481 sites | Matched native readouts only, with both paid in each deployment. These are the heads used in the timing experiment. |
| [MA-1079 mean](../../ma-1079-dofa-wavelength-filter/mean_filter/RESULTS.md) | C and D accuracy on the same 455 new sites | All eleven methods. Matched heads inherited. |
| [MA-1080 urban](../../ma-1080-dofa-sensor-wavelength/RESULTS.md) | Held Landsat and Sentinel mIoU | All complete methods with a trained policy. The sign reversal was an intervention. |
| [MA-1080 Chesapeake](../../ma-1080-dofa-sensor-wavelength/chesapeake/RESULTS.md) | Held Landsat and Sentinel mIoU | Both single-image exposures and the refitted constant sign are included. Inference-only interventions are omitted. |

The matched and mean panels share filter generators and classifier pairs. Their estimates are correlated. The two segmentation tasks share a frozen calibration and architecture. The means in the four rows above reflect different tasks, labels, images, batches, or fitted objects. Never compare their scores as a common scale. No pooling across studies or selection based on the count of wins.

## Reading a point

For two lists A and B, comparisons prefer higher mean quality on **both** lists and lower total serialized bytes. The optional axes additionally minimize:

* `mac` uses the main multiply-accumulate proxy for one batch at the reported size.
* `gen` uses median filter generation time on each list separately.
* `batch` uses median full batch time on each list separately.
* `all` uses all of those axes.

An alternative dominates if it is at least as good on every selected axis and strictly better on at least one. No rounding tolerance is used for dominance. The two scopes include all observed deployments or exclude the exact compiled two-list catalog. The latter scope does not certify new-spectrum support. A nearest-wavelength interpolator, constant outputs or a few private residuals have their own support assumptions.

The chart plots total bytes and the **lower** of the two quality differences relative to native, multiplied by 100. The dominance test retains both differences separately. Thus a plotted point can appear below another while being more accurate on one list. Close or overlapping points can be selected through the table or dropdown. The slider gives a descriptive upper bound on the loss tolerated on each list. It does not change the computed Pareto set or any scientific decision. Tied minimum-size eligible models are displayed in descending order of the lower quality difference. The next criterion is the method identifier.

A small storage difference, one additional correct classification, or CPU noise can move a point onto this frontier. Real stationarity, equivalence and transfer require more evidence. In particular, the urban rotation retains a storage–quality point because the free alternative costs 21,600 more bytes. The registered rotation accuracy gate still failed. Inference times include the same per-batch filter generation boundary within each study. Only the quoted median timings and not high percentiles enter this map. Use the source reports for intervals, full timing traces, provenance, exact support checks and decision logic.

## Rebuild

From this directory with Python 3.12:

```bash
python -B frontier.py
python -B frontier.py --check
python -B -m unittest discover -s tests
python -B screen.py
```

The first three commands use only the standard library. The last one uses Playwright and local Chromium for a responsive offline check. `--review` on the builder and `--subset` on the screen check are development views. A complete build requires each input to have a passing replay, exact serialization checks and the verified table hash. The additional timing records for the two EuroSAT studies are also verified by hash. The code consumes signed-off study outputs and does not open source imagery or train models.

Data credits and access terms are in the four linked reports. All files in this folder summarize aggregate predictions or costs.

## Reading the four observed comparisons

The 316 input scores produce 44 paired deployments. When counting total bytes and both mean qualities, the rotation on the matched EuroSAT study is dominated by a free map at equal bytes. The spatial-mean amendment retains an ordinary rank-8 plus mean point. The added orthogonal factor is dominated. In urban, the free map scores higher on both axes but uses 21,600 B more than the rotation. In Chesapeake, rotation has a slight lead over free on both axes and uses 21,600 B less. Both segmentation panels retain the rotation on this frontier. Neither passes its preregistered quality threshold. On Chesapeake, adding batch timings increases the number of nondominated points from three to nine. Small perturbations in runtime can change that list.
