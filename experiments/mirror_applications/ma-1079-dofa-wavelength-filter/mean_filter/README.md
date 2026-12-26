# MA-1079 AM-04 · Preserve one spatial projection across wavelengths

[Plan](PROTOCOL.json) · [Prepared files](runs/PREPARED.json) · [Status](STATUS.md)

The previous known-band repair isolated a nearly constant spatial mode. The new generator retains that mode directly from the pretrained projection for any wavelength and context. Neither color labels nor a list-indexed filter residual are used in the new compression. A native readout for each of the two spectra is inherited and charged.

For each band, the original kernel is an affine function of its native 128-dimensional context. Arrange the result into 256 spatial rows and 768 channels. Define a sign vector over spatial rows, with all entries one for the mean arm or alternating signs in both axes for the checkerboard. Take the signed average of every column of the affine weight tensor and its intercept. Store the resulting 768 × 129 map. Remove the same component from every compressed basis atom, then add back the sign vector times the generated channel statistic at prediction time. A channel-only view commutes with the spatial projection. Both arms have the same representation size and dense MACs. A full additional atom at rank 9 tests whether storing more arbitrary basis directions would suffice.

The projection is a simple non-orthogonal control. The separate comparison of an orthogonal channel transform to an unrestricted transform after matching means addresses specificity. See [source provenance](../SOURCES.md) and the [previous matched task](../matched/README.md).
