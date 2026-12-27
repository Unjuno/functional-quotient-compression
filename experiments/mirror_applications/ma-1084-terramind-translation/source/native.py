import os
import sys
import types
from pathlib import Path

root = Path(os.environ["EO"])
mods = ["S1RTC", "S2L2A"]


def imports():
    for name in [
        "terratorch",
        "terratorch.models",
        "terratorch.models.backbones",
        "terratorch.registry",
    ]:
        m = types.ModuleType(name)
        m.__path__ = [str(root / "terratorch" / name.replace(".", "/"))]
        sys.modules[name] = m
    m.TERRATORCH_BACKBONE_REGISTRY = m.TERRATORCH_FULL_MODEL_REGISTRY = (
        types.SimpleNamespace(register=lambda f: f)
    )
    from terratorch.models.backbones.terramind.model import terramind_register as reg
    from terratorch.models.backbones.terramind.tokenizer import (
        tokenizer_register as tok,
    )

    tok.hf_hub_download = reg.hf_hub_download = lambda filename, **kwargs: str(
        root / filename
    )
    return reg


def build(reg, i):
    return reg.terramind_v1_tiny_generate(
        modalities=[mods[1 - i]],
        output_modalities=[mods[i]],
        pretrained=True,
        standardize=True,
        decoding_steps=1,
        timesteps=4,
    ).eval()
