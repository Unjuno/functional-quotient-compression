import sys, types, torch as t
from pathlib import Path
import gluonts

pkg = types.ModuleType("gluonts.torch")
pkg.__path__ = [str(Path(gluonts.__file__).parent / "torch")]
sys.modules["gluonts.torch"] = pkg
from lag_llama.model.module import LagLlamaModel
from gluonts.torch.distributions.studentT import StudentTOutput


class Loss:
    pass


class Head:
    pass


file = Path("/dev/shm/lag.ckpt")


def load():
    with t.serialization.safe_globals(
        [
            (Loss, "gluonts.torch.modules.loss.NegativeLogLikelihood"),
            (Head, "gluonts.torch.distributions.studentT.StudentTOutput"),
        ]
    ):
        d = t.load(file, weights_only=True, map_location="cpu")
    kw = d["hyper_parameters"]["model_kwargs"]
    kw["distr_output"] = StudentTOutput()
    model = LagLlamaModel(**kw)
    model.load_state_dict(
        {k.removeprefix("model."): v for k, v in d["state_dict"].items()}
    )
    return model.eval()


if __name__ == "__main__":
    print(type(load()))
