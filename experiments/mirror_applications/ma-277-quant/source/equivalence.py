"""Post-hoc functional equivalence only, no refitting or gate changes."""

from bench import view, t, json

t.manual_seed(277100)
x = t.randn(4, 128, 64)
a = t.randn(4, 64) * 0.3


# OFT applies one Cayley stage. Transpose adjacent middle axes for stride two.
def swap(x):
    return x.reshape(4, 128, 16, 2, 2).transpose(-1, -2).reshape_as(x)


p, q = (a / 2).tan().chunk(2, 1)
y = view(x, p, "oft")
y = swap(view(swap(y), q, "oft"))
delta = (y - view(x, a, "mirror")).abs().max().item()
assert delta < 2e-6
print(json.dumps(dict(seed=277100, max_absolute_error=delta)))
