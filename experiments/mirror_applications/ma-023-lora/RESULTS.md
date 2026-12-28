# MA-023
H Rank-space rotation improves noisy adapter recovery against generated rank maps.
T 23011–13. Aligned MSE 2.359e-6 vs free 5.462e-6, linear hypernetwork 1.685e-5, bank 7.603e-4. Adapter bytes 1184 vs 1216, 1344 and 8320. Mean eval .663 ms vs bank .339 ms. Private .12435 vs .000740 bank.
D PROMISING only under matched structure. No speed advantage established.
C The one-angle constraint rejects radial noise. Both known factors and the exact teacher family simplify the problem. MA-021 and MA-022 used different worlds, so these raw errors cannot rank sides.
U Shared-template learning, partial alignment and empirical LM tasks.
