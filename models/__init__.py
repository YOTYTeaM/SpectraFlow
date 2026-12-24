import os
from typing import Optional

import torch

from .spectraflow_v1 import SpectraFlowV1
from .spectraflow_v2 import SpectraFlowV2

RELEASE_BASE_URL = "https://github.com/YOTYTeaM/SpectraFlow/releases/download/v1.0.0"

PRETRAINED_MODELS = {
    "SpectraFlow_v1_iter1.26M": {
        "version": "v1",
        "url": f"{RELEASE_BASE_URL}/SpectraFlow_v1_iter1.26M.pth",
        "cfg": dict(
            scale=4,
            embed_dim=144,
            num_blocks=21,
            trunk_kernel_sizes=[7] * 16 + [3] * 5,
            trunk_use_attn=[True] * 16 + [False] * 5,
            fuse_kernel_size=3,
        ),
    },
    "SpectraFlow_v2_iter2.1M": {
        "version": "v2",
        "url": f"{RELEASE_BASE_URL}/SpectraFlow_v2_iter2.1M.pth",
        "cfg": dict(
            scale=4,
            embed_dim=144,
            num_blocks=21,
            trunk_kernel_sizes=[7] * 16 + [3] * 5,
            trunk_use_attn=[True] * 16 + [False] * 5,
            num_refine_blocks=2,
            refine_expansion=2.0,
            refine_kernel_sizes=3,
        ),
    },
}


def build_model(version: str = "v2", **kwargs) -> torch.nn.Module:
    if version == "v1":
        return SpectraFlowV1(**kwargs)
    if version == "v2":
        return SpectraFlowV2(**kwargs)
    raise ValueError(f"Unknown version '{version}'. Expected 'v1' or 'v2'.")


def _extract_state_dict(raw_obj: dict) -> dict:
    sd = raw_obj.get("state_dict", raw_obj)
    if any(k.startswith("ema_model.") for k in sd):
        return {k[len("ema_model."):]: v for k, v in sd.items() if k.startswith("ema_model.")}
    if any(k.startswith("model.") for k in sd):
        return {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    return sd


def load_model(
    weights: str = "SpectraFlow_v2_iter2.1M",
    version: Optional[str] = None,
    device: str = "cpu",
) -> torch.nn.Module:
    if weights in PRETRAINED_MODELS:
        spec = PRETRAINED_MODELS[weights]
        model = build_model(spec["version"], **spec["cfg"])
        state = torch.hub.load_state_dict_from_url(spec["url"], map_location="cpu", check_hash=False)
    elif os.path.isfile(weights):
        if version is None:
            version = "v1" if "v1" in os.path.basename(weights).lower() else "v2"
        model = build_model(version)
        state = torch.load(weights, map_location="cpu", weights_only=False)
    else:
        available = ", ".join(PRETRAINED_MODELS.keys())
        raise FileNotFoundError(
            f"Weights '{weights}' not found as a local file or pretrained name. Available: {available}"
        )

    model.load_state_dict(_extract_state_dict(state), strict=True)
    return model.to(device).eval()


__all__ = ["SpectraFlowV1", "SpectraFlowV2", "PRETRAINED_MODELS", "build_model", "load_model"]
