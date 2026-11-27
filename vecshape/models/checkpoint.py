import json

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(model_type, config, path, half_linear=False):
    """Build ``model_type`` from ``config`` and load its safetensors weights.

    With ``half_linear``, Linear weights are cast to FP16 one tensor at a time while
    streaming from disk, so peak RAM is the FP16 footprint instead of the full FP32 file.
    Normalization weights stay in FP32 for autocast.
    """
    with torch.device("meta"):
        model = model_type(**config)
    if half_linear:
        linear = {
            f"{name}.{param}" if name else param
            for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
            for param, _ in module.named_parameters(recurse=False)
        }
        weights = {}
        with safe_open(str(path), framework="pt") as stream:
            for key in stream.keys():
                tensor = stream.get_tensor(key)
                weights[key] = tensor.half() if key in linear else tensor
    else:
        weights = load_file(path)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)
