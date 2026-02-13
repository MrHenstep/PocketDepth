from __future__ import annotations

from typing import Any, Callable, Dict, Mapping

from src.models.base import DepthModel
from src.models.reference.depth_anything_v2 import DepthAnythingV2ReferenceModel
from src.models.reference.midas_dpt import MidasDPTLargeReferenceModel

ModelBuilder = Callable[..., DepthModel]


MODEL_REGISTRY: Dict[str, ModelBuilder] = {
	"depth_anything_v2_small": lambda **kwargs: DepthAnythingV2ReferenceModel(
		model_id=kwargs.pop("model_id", "depth-anything/Depth-Anything-V2-Small-hf"),
		**kwargs,
	),
	"midas_dpt_large": lambda **kwargs: MidasDPTLargeReferenceModel(
		model_name=kwargs.pop("model_name", "DPT_Large"),
		**kwargs,
	),
}


def build_model(model_key: str, **kwargs: Any) -> DepthModel:
	if model_key not in MODEL_REGISTRY:
		available = ", ".join(sorted(MODEL_REGISTRY.keys()))
		raise ValueError(f"Unknown model '{model_key}'. Available: {available}")
	return MODEL_REGISTRY[model_key](**kwargs)


def build_model_from_config(config: Mapping[str, Any]) -> DepthModel:
	model_name = config.get("name")
	if not model_name:
		raise ValueError("Model config must include a 'name' field.")
	model_kwargs = dict(config.get("params", {}))
	return build_model(model_name, **model_kwargs)


__all__ = [
	"DepthModel",
	"DepthAnythingV2ReferenceModel",
	"MidasDPTLargeReferenceModel",
	"MODEL_REGISTRY",
	"build_model",
	"build_model_from_config",
]
