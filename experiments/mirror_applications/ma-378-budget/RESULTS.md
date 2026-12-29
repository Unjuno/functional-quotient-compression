# MA-378
H Allocating two rank-four readout corrections by calibration recovery lowers aligned mean NMSE by 1% vs first-two and last-two allocation, within 10% of all-seven corrections, at <=110% plain bytes.
T [378011, 378012, 378013]. NMSE selective 0.165025, first 0.165025, last 0.177606, all 0.160339, shared 0.179466. 23168 B. Selected widths {378011: [16, 32], 378012: [16, 32], 378013: [16, 32]}. Means (aligned NMSE, stress NMSE, bank bytes, us per 1024 across widths) {'all': (0.1603392, 0.1910194, 27008, 76.4295241), 'first': (0.1650253, 0.1962889, 23168, 64.6876667), 'last': (0.1776059, 0.2082195, 23168, 65.4913813), 'mirror': (0.1650253, 0.1962889, 23168, 64.5691429), 'plain': (0.1794657, 0.2103832, 21632, 58.0119047), 'private': (0.1527596, 0.1818426, 86144, 60.904619)}.
D FAIL on CPU.
C Static placement can capture systematic width effects. Calibration may overestimate test recovery.
U Different operators, more adaptation data and real models.
