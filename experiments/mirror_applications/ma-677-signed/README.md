# MA-677 · Signed private correction

PA148 and PA18 mechanism screen. Uses MA-676 teacher and initialization with new seeds. The scalar fold discards sign per atom. Activate a private rank-r correction when the largest absolute scaled hidden response originated below threshold. The control called random uses the sign of Gaussian input coordinate zero. A learned sigmoid instead uses a task vector. Hard selection is nondifferentiable.

    export PYTHONPATH=source OPENBLAS_NUM_THREADS=1
    python -m unittest discover -s tests
    python source/signed.py development
    python source/signed.py fresh

All weights including selection parameters are paid in float32 with a three-byte header. Private_B_task reports just private matrix pairs. The sigmoid gate adds 48 bytes per task. Each timing averages fifty batches after decoding. All projections run before masking. The MAC count excludes selection operations.
