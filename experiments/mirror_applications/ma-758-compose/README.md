# MA-758 · Simultaneous control fusion

PA191 and PA193. Uses MA-756 digit conditions, frozen denoiser training and serializer. Fit on single and paired condition maps. Test on pairs and a withheld four-way combination. For Mirror, normalize signed spatial weights across active inputs at each pixel before one shared rank-eight adapter. Native spatial mixing divides by active count instead. Separate gains and fused gains use identical learned tensors with the same projections.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/compose.py development
    python source/compose.py fresh

Count every projection. The fused gain control projects each input separately before one output projection. Early fusion includes weight multiplication and reduction, with L1 normalization for Mirror. Matrix MACs exclude these scalar operations. Timings include selection, normalization and mixing on already available control maps. The payload includes all trainable and frozen tensors plus the shape header.
