# MA-414 | Attribute extrapolation

PA79 motivates evaluating unseen attributes. Fit noisy cosine and sine observations on the unit circle. Compare nearest lookup, linear or quadratic regression on the coefficients and regression on their principal angles. Quadratic design has rank five on the circle because the squared coordinates sum to one. Stress injects radial dependence invisible to all training observations.

Run python source/bench.py development then fresh with single-threaded NumPy. The error column is the radius 0.4 audit inside the convex hull but off the training manifold. Outside uses radius 1.6. Timings cover inner query generation of coefficients and application. Matrix MACs and elementwise pair multiplies are reported separately.
