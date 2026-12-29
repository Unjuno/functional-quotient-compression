# MA-108
H Scaled paired rotation transfers within .001 of dense alignment at lower storage and beats ordinary diagonal gains.
T [108011, 108012, 108013]. modality transfer excess 3.4871e-15 vs dense 2.0031e-14 and best cheap 0.12568. Model 8576 vs dense 12416 B. Mean eval 0.115 vs dense 0.076 ms per 512 inputs.
D PROMISING on aligned teachers. Negative excess 0.25415 vs gain 0.38245 and dense 0.32291.
C The paired teacher supplies exactly the assumed structure. Tied decoding and known correspondences simplify transfer.
U Real text, unknown correspondences and learned base tables.
