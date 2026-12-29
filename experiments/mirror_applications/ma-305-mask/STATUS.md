# MA-305
H Pair-angle logit interpolation cuts mean aligned interior NMSE and first difference error >=10% vs mask and logit interpolation at <=75% logit bytes.
T [305011, 305012, 305013]. Interior NMSE Mirror 0.000264, logit 0.000188, mask 0.001338. 8384 vs logit 12416 vs effective weights 8320 B. Means (aligned NMSE, stress NMSE, first difference error, RMS second difference, ms per 4352) {'logit': (0.00018764, 0.00971704, 0.0160694, 0.00078236, 0.11971333), 'mask': (0.00133809, 0.0, 0.11873398, 1.6e-07, 0.10508266), 'mirror': (0.00026375, 0.26225166, 0.00790466, 0.00104092, 0.216584), 'nearest': (0.01033565, 0.05453131, 13.24415302, 0.06739114, 0.10328367), 'weight': (0.00133809, 0.0, 0.11873397, 1.6e-07, 0.08993033)}.
D FAIL on CPU.
C Teacher geometry favors the angle path. Fixed-backbone linear mask mixing is algebraically equivalent to averaging effective weights.
U Learned masks and nonlinear networks.
