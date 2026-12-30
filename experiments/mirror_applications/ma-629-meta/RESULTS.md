# MA-629
H VQ16 plus two private updates halves signal NMSE vs VQ16 and beats direct 4-bit at smaller total bytes for 512 signals.
T [629011, 629012, 629013]. Signal NMSE sparse 0.014080, VQ 0.141691, direct4 0.007401. Payload 3584 vs direct4 5376 B. Gate wins 1/3. Means (NMSE, bytes, synthesis ms for 512) {('vq', 'aligned'): (0.141691, 1024.0, 0.026918), ('vq', 'stress'): (0.542541, 1024.0, 0.0262687), ('mirror', 'aligned'): (0.0140805, 3584.0, 0.0256873), ('mirror', 'stress'): (0.290555, 3584.0, 0.029057), ('dense', 'aligned'): (0.001428, 6144.0, 0.0255447), ('dense', 'stress'): (0.00392445, 6144.0, 0.026711), ('four', 'aligned'): (0.00740092, 5376.0, 0.0273033), ('four', 'stress'): (0.00731679, 5376.0, 0.0261353), ('eight', 'aligned'): (2.29478e-05, 9472.0, 0.0260423), ('eight', 'stress'): (2.19162e-05, 9472.0, 0.0292453), ('pq', 'aligned'): (0.136021, 1792.0, 0.025678), ('pq', 'stress'): (0.311375, 1792.0, 0.026367)}
D FAIL on synthetic sinusoidal signals.
C Dictionary estimation error can make sparse residuals dense. Direct quantization avoids dictionary cost.
U Learned implicit decoders and entropy coding.
