# MA-433
Run OPENBLAS_NUM_THREADS=1 python source/bench.py fresh and PYTHONPATH=source python -m unittest discover -s tests with NumPy. With D = inverse(I-W), Sherman Morrison gives D + (Du)(vD)/(1-vDu). Compile once before inference. MAC excludes checks and additions. Residual uses original double precision coefficients. See STATUS.md.

## Family redesign
MA-432 repeatedly propagates an exactly executable linear packet. MA-433 repeats a linear map whose solution compiles to a same-size direct view. Both spend extra evaluations on linear structure without a quality gain. For further continuous-depth studies first establish a nonlinear need or a storage advantage over compiled maps. For MA-435 hold recurrent scan count constant and compare factor storage directly.
