from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image

from src.config.config_loader import Config
from src.models import build_model_from_config
from src.utils.io import save_npy
from src.utils.visualization import save_depth_viz


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(path_str: str, root: Path) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_image_tensor(image_path: Path) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)


def depth_2d(prediction: torch.Tensor) -> np.ndarray:
    if prediction.ndim == 4:
        depth = prediction[0, 0]
    elif prediction.ndim == 3:
        depth = prediction[0]
    elif prediction.ndim == 2:
        depth = prediction
    else:
        raise ValueError(f"Unexpected prediction shape: {tuple(prediction.shape)}")
    return depth.detach().cpu().numpy().astype(np.float32)


def run_single_image_inference(config_path: str) -> Dict[str, Any]:
    cfg = Config(config_path).as_dict()
    root = project_root()

    model_cfg = dict(cfg["model"])
    model_params = dict(model_cfg.get("params", {}))
    device_override = cfg.get("device")
    if device_override:
        model_params["device"] = device_override
    model_cfg["params"] = model_params

    model = build_model_from_config(model_cfg)

    image_path = resolve_path(cfg["input_image"], root)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    output_cfg = cfg.get("output", {})
    output_dir = resolve_path(
        output_cfg.get("dir", "outputs/benchmarks/phase1_test_image"),
        root,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    image_tensor = load_image_tensor(image_path)
    prediction = model.predict(image_tensor)
    depth = depth_2d(prediction)

    model_name = model_cfg["name"]
    depth_npy_path = output_dir / f"{model_name}_depth.npy"
    depth_viz_path = output_dir / f"{model_name}_depth_viz.png"

    save_npy(depth, depth_npy_path)
    viz_cfg = cfg.get("visualization", {})
    save_depth_viz(
        depth,
        str(depth_viz_path),
        cmap=viz_cfg.get("cmap", "plasma"),
    )

    result = {
        "model": model_name,
        "image": str(image_path),
        "depth_npy": str(depth_npy_path),
        "depth_viz": str(depth_viz_path),
        "shape": list(depth.shape),
        "dtype": str(depth.dtype),
        "min": float(depth.min()),
        "max": float(depth.max()),
    }

    print(
        "Model={model} Shape={shape} Dtype={dtype} Min={min:.6f} Max={max:.6f}".format(
            **result
        )
    )
    print(f"Saved depth: {depth_npy_path}")
    print(f"Saved visualization: {depth_viz_path}")

    return result
