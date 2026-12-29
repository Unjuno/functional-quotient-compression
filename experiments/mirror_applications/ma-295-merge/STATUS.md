# MA-295
H Angle interpolation cuts aligned NMSE >=10% vs dense interpolation and uniform soup at <=60% dense endpoint bytes and stays within .002 of projected linear interpolation on shifted inputs.
T [295011, 295012, 295013]. Interior NMSE Mirror 0.0000017, dense 0.0021786, chord 0.0020765, polar 0.0000893. 1184 vs dense 2176 B. Means (aligned NMSE, shifted input NMSE, stress NMSE, ms per 1536 inputs) {'chord': (0.0020765, 0.0021623, 0.0264137, 0.0251217), 'dense': (0.0021786, 0.0022114, 0.0001002, 0.0133937), 'mirror': (1.7e-06, 1.7e-06, 0.0264116, 0.027489), 'polar': (8.93e-05, 9.64e-05, 0.0147891, 0.3274013), 'soup': (0.0313066, 0.032428, 0.0069706, 0.0090603)}.
D PROMISING on CPU.
C The teacher follows the same angle path. Linear interpolation should win on additive displacements.
U Actual fine-tuning basins and natural distribution shifts.
