# MA-267
H At 25% private tasks Mirror corrections reduce aligned mean NMSE >=10% vs matched gains and VeRA, within .01 of VeRA plus private rank one LoRA at <=35% independent bytes.
T [267011, 267012, 267013]. 25% private NMSE Mirror 0.11322, gain 0.11966, rank one 0.05920, VeRA 0.12200, full 0.00000. 834 vs full 4224 B. Aligned NMSE by private count 1/2/4/8, stress at 2, aligned ms at 2 (fixed controls repeated) {'full': ([0.0, 0.0, 0.0, 0.0], 0.0, 0.0293), 'gain': ([0.12, 0.11966, 0.11966, 0.11966], 0.88947, 0.0691), 'mirror': ([0.11839, 0.11322, 0.11322, 0.11322], 0.88446, 0.0852), 'rank': ([0.08692, 0.0592, 0.0592, 0.0592], 0.73722, 0.0695), 'vera': ([0.122, 0.122, 0.122, 0.122], 0.89001, 0.04)}.
D NOT ESTABLISHED on CPU.
C Dense orthogonal changes may require mixing across pairs. Additive SVD has more private parameters.
U Real adapter banks and non-oracle task selection.
