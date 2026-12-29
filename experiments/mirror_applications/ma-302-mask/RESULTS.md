# MA-302
H Cyclic logit reconstruction preserves 98% decisions and halves aligned mask bits vs independent packed masks with lower NMSE than shared majority and equal-size random shift.
T [302011, 302012, 302013]. Agreement 0.85750, bit error 0.01770, 1152 vs 16384 mask bits. Total 4368 vs 6272 B. Means (aligned NMSE, stress agreement, aligned Hamming diversity, ms per 4096 inputs) {'mirror': (0.037154, 0.280355, 0.474311, 0.234864), 'packed': (0.0, 1.0, 0.475515, 0.075762), 'random': (0.790561, 0.271729, 0.354563, 0.230558), 'shared': (0.759764, 0.279134, 0.0, 0.095462), 'xor': (0.0, 1.0, 0.475515, 0.185896)}.
D FAIL on CPU.
C Small mask changes can flip close decisions. Post-hoc exact corrections cost 4915 to 5001 B total aligned, over 17 kB on stress.
U Learned masks and private correction runtime.
