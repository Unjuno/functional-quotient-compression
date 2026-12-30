# MA-630
H Summed learned codes give residual NMSE <=.05 on held-out ordered compositions and <=.01 on midpoint interpolation.
T [630011, 630012, 630013]. Composition NMSE sum 0.11535, sequential 6.49e-13, midpoint interpolation 5.46e-13. Payload 2432 vs product 2176 B. Gate wins 0/3. Means (NMSE, bytes, ms per batch) {('mirror', 'aligned'): (0.115353, 2432.0, 0.178063), ('mirror', 'stress'): (0.343862, 2432.0, 0.0889167), ('sequential', 'aligned'): (6.4892e-13, 2432.0, 0.191649), ('sequential', 'stress'): (6.0422e-13, 2432.0, 0.145011), ('delta', 'aligned'): (0.115353, 2176.0, 0.0722167), ('delta', 'stress'): (0.343862, 2176.0, 0.0731197), ('reverse', 'aligned'): (0.229133, 2432.0, 0.155042), ('reverse', 'stress'): (0.682982, 2432.0, 0.146571), ('midpoint', 'aligned'): (5.45661e-13, 2432.0, 0.081973), ('midpoint', 'stress'): (4.54251e-13, 2432.0, 0.0842217), ('product', 'aligned'): (2.26425e-13, 2176.0, 0.188147), ('product', 'stress'): (2.66393e-13, 2176.0, 0.0976747)}
D FAIL on synthetic linear maps.
C Addition cannot distinguish reversed orders. The product term restores order information.
U Nonlinear learned composition and transfer.
