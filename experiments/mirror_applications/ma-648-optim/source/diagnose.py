"""Post-hoc dev only. Preserve explicit scaling while removing recurrent context."""

from bench import fit, trajectory, torch

s = 2 ** (torch.arange(3.0)[:, None] + 0.5)
torch.manual_seed(648000)
a = s * (0.2 + 0.8 * torch.rand(3, 2048))
p = fit(2 ** torch.arange(4.0)[:, None], "mirror")
for label in ["original", "zero_log_input", "zero_history_and_log"]:
    if label != "original":
        p[0][-1].zero_()
    if label.startswith("zero_history"):
        p[0][:8].zero_()
    print(label, trajectory(a, s, p)[-1].mean().item())
