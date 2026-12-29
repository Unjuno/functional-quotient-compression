# MA-293
H Signed angle composition lowers held-out mean aligned NMSE >=10% vs task arithmetic and polar-normalized arithmetic at <=30% dense bank bytes.
T [293011, 293012, 293013]. Signed NMSE Mirror 0.00039, sum 0.06570, polar 0.01693, product 0.01294. 1344 vs sum 7296 B. Means (aligned NMSE, stress NMSE, aligned plus, minus, ms per 7680 inputs) {'gain': (0.312301, 0.101197, 0.287312, 0.337082, 0.05981), 'mirror': (0.00039, 0.101589, 0.000397, 0.000382, 0.107663), 'polar': (0.016932, 0.06089, 0.009751, 0.024056, 2.686576), 'product': (0.012945, 0.069542, 0.012847, 0.013042, 0.094912), 'sum': (0.065704, 0.011462, 0.041012, 0.090198, 0.053572)}.
D PROMISING on CPU.
C The aligned teacher exactly matches pair rotations. Projected matrix multiplication reproduces angle composition in a separate diagnostic.
U Pretrained task deltas and unknown rotation planes.
