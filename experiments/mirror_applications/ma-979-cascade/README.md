# MA-979 | PA287 composition proxy

In a scratch checkout with NumPy and PYTHONPATH=source run
`python -m unittest discover -s tests`, `python source/product.py development`, `python source/product.py fresh`.
Apply a diagonal phase then unitary FFT per stage. The 64 task indices select two stages by integer division and remainder. Mirror is ordinary stagewise circular averaging. The merged control adds both phase masks and traverses only one stage. All 12-bit settings occupy uint16. The byte control uses uint8. Timings include decoding and synthesis of all eight columns. Transmission and relative input power assume identical per-stage attenuation. Serial slots assume no pipeline overlap.
