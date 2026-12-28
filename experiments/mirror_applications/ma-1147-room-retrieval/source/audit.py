"""Post hoc exact pruning of unselected source rooms for fixed enrollment."""

from room import *

a, x = load("ofc")
g, b = zip(*(load(n) for n in ["ane", "e1b", "e1c"]))
for seed in [114701, 114702, 114703]:
    j, k = split(seed)
    state = fit("view", g[0], np.stack(b), a[j], x[j])
    idx = state[2][0]
    thin = [g[0], state[1][idx : idx + 1], np.zeros(1, "u1"), *state[3:]]
    m, out, size, bank, h = codec("view", thin)
    before = codec("view", state)[1]
    assert np.array_equal(render(m, before, a[k]), render(m, out, a[k]))
    print(seed, int(idx), size, bank, h)
