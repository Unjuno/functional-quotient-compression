# MA-1079 · DOFA wavelength filters

Storage, mechanism and CPU screen. The baseline is the frozen official DOFA ViT-B/16 (PA345) and an ordinary ridge readout on the EuroSAT spatial split. [Protocol](PROTOCOL.json) defines calibration, held band lists, spatial checks, controls, timing and gates before development.

## H · Hypothesis

Can one orthogonal channel map supply a second bank of useful band filters at fixed footprint? The candidate must both retain native quality and beat simple linear controls at comparable cost.

## Mirror insertion

Replace only the final affine map from the current wavelength and context representation to each flattened 16 × 16 × 768 filter. A pair of coordinates per basis atom drives one direct and one transformed combination. The channel map is learned once by Procrustes in filter space. The upstream encoder, generated bias, trunk and native-trained head stay frozen. A dense linear combination of 2r atoms can always represent this form. Any advantage has to come from storing and using the structure. The equal-byte ordinary alternative stores three extra atoms in place of the channel map. A free map tests whether orthogonality is useful.

## Evidence boundaries

Holdout applies to filter compression and a new downstream probe. The public model may have seen these wavelengths or regions. The test uses nominal band centers and 64 × 64 patches, limited to one instrument family. The closed compiled arm is charged for both allowed adapters. No transfer claim to different satellites. See [status](STATUS.md) and [data and software](SOURCES.md).
