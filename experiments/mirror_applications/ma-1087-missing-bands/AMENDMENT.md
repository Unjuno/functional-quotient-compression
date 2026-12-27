## Diagnostic after frozen FAIL

The gap to mask-aware calibration conflates knowing the evaluation masks and storing private weights. Keep the decision unchanged. Fit joint, mask, gate, rank4 and View on the exact five calibration masks using only training images, same optimizer, normalization, seeds and steps as the private calibration bank. Report all as descriptive replays on already scored images. No further selection.
