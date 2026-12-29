# MA-394
H Output pair rotation and scale lowers aligned NLL by .01 vs exact and gain tying, within .02 of untied and separate projection, <=60% untied bytes.
T [394011, 394012, 394013]. NLL rotation 3.74065, tied 3.80057, gain 3.77872, project 3.73615, untied 3.73443. 4608 vs full 8832 B. Means (aligned NLL, head, tail, stress NLL, bytes, MACs, us per decode) {'full': (3.7344254, 3.8136264, 3.496822, 4.0706232, 8832, 26112, 32.7990007), 'gain': (3.7787189, 3.8551257, 3.5494986, 4.205726, 4608, 13824, 37.8149986), 'mirror': (3.7406469, 3.8168635, 3.511997, 4.1410322, 4608, 13824, 108.5170018), 'project': (3.7361542, 3.8150898, 3.4993471, 4.1236879, 5760, 26112, 35.0826667), 'tied': (3.8005679, 3.8668008, 3.6018689, 4.3561934, 4480, 13824, 23.8996678)}.
D PROMISING on CPU.
C The teacher uses the proposed role transform. Separate projections can absorb linear rotations.
U Cached decoding, hierarchical softmax and real corpora.
