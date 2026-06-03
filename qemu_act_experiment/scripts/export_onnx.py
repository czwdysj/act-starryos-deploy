import torch
from pathlib import Path
import sys


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from act.configuration_act import ACTConfig
from act.modeling_act import ACTModel


MODEL_PATH = PROJECT_ROOT / "output" / "train" / "model.pt"
ONNX_PATH = PACKAGE_DIR / "models" / "act.onnx"


class ACTExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, state):
        output = self.model(
            image,
            state,
            action_target=None,
            infer_cvae=False,
        )
        return output["action"]


def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

    state_dict = ckpt["model_state_dict"]
    config_dict = ckpt.get("config", {})

    config = ACTConfig(**config_dict)
    model = ACTModel(config)
    model.load_state_dict(state_dict)
    model.eval()

    return model, config_dict


def main():
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)

    model, config = load_model()
    wrapper = ACTExportWrapper(model)
    wrapper.eval()

    dummy_image = torch.randn(1, 1, 3, 224, 224)
    dummy_state = torch.zeros(1, config.get("state_dim", 2))

    torch.onnx.export(
        wrapper,
        (dummy_image, dummy_state),
        ONNX_PATH,
        input_names=["image", "state"],
        output_names=["action"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    print(f"ONNX exported to: {ONNX_PATH}")


if __name__ == "__main__":
    main()
