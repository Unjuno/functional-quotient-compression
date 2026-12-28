# MA-959 | Orbit information audit

PA275 covariance and PA241 alignment caution. With a canonical filter w, output channel j is its response to the patch rotated by minus j quarter turns. A rotated input permutes channels. Gauge applies a cyclic shift then its inverse. Orbit retains the shift. Inverting each address before least squares reduces the shared fit to averaging fitted canonical filters because tasks have identical design matrices. Residual stores the mean and four deviations explicitly.

Run in a scratch copy with NumPy, OPENBLAS_NUM_THREADS=1 and PYTHONPATH=source:
`python -m unittest discover -s tests`, `python source/audit.py development`, `python source/audit.py fresh`.
Spread divides task-centered RMS by total RMS over all entries. Invariant uses channel RMS before centering. Covariance measures maximum absolute discrepancy on rotated held inputs. Times are microseconds per task-patch in a joint four-task batch. MAC counts are for the entire four-task vector per patch. Header 64 bytes, four address bytes, native float64 arrays.
