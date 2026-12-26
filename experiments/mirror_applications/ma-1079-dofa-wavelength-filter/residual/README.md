# MA-1079 AM-03 · Paid single-band exceptions

[Preregistered intervention](PROTOCOL.json) · [Results](RESULTS.md) · [Verification](VERIFICATION.json)

This retrospective diagnosis asks how much one known 705 nm filter explains of the AM-02 C-panel error. For a fixed generator and readout, replace one output, replace all other outputs, or add a low-rank residual from the known teacher for C. Every serialized exception stores the full list, method, reconstruction metadata, indices and factors. No lookup on D can use a C exception. The deployed payload includes the parent C+D bundle and that exception.

To recreate from scratch, follow the [parent instructions](../README.md) and [AM-02](../matched/README.md) including the parent restoration step. From the AM-02 folder, restore the matching artifacts and run the following commands.

```bash
export PYTHONPATH=../source:source
python -B verification/restore.py
cd ../residual
export PYTHONPATH=../source:../matched/source:source
python -B -m unittest discover -s tests -v
python -B source/run.py
python -B source/alignment.py
python -B source/verify.py
```

The original measurement partly overlapped verification work. Wall times are reported for provenance only. No latency recommendation follows. The after-the-fact singular-vector diagnostic is separated in [SPATIAL_ALIGNMENT.json](runs/SPATIAL_ALIGNMENT.json).
