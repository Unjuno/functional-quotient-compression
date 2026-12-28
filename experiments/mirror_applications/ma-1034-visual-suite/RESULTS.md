# MA-1034
H Fixed pair rotation before four-bit storage improves joint quality at equal cost.
T Three independent CIFAR subsets and DAVIS cows, parkour, soapbox sampled every fifth frame plus last. Frozen SAM2.1 tiny and CLIP B32. Native JF .602880, int8 .603083, direct .603416, rotation .603604. Last third .576851 direct vs .582537 rotated. Novel accuracy and H zero throughout. Variable bytes 668808 for either int4 vs 1182980 mean native. Full payload 761932386 vs 762446558 B. Wall 18.37 s rotated vs 20.27 direct, concurrent CPU jobs prevent speed inference.
D NOT ESTABLISHED for fixed rotation. Mean improvement .000188 misses .005. Development selector chose direct twice and therefore FAILs the strict improvement test.
C Mixing image and text prototypes only for base classes may bias all predictions toward base. Classification is uninformative for novel transfer. Video results are compatible with ordinary quantization.
U Balanced calibration, more objects, full frame rate and independent timing.
