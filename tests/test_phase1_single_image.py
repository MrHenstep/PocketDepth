from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.pipeline.single_image_inference import run_single_image_inference


class _FakeDepthModel:
    def predict(self, image_tensor: torch.Tensor) -> torch.Tensor:
        _, _, h, w = image_tensor.shape
        depth = torch.linspace(0.0, 1.0, h * w, dtype=torch.float32).reshape(1, 1, h, w)
        return depth


def _write_test_image(path: Path, width: int = 20, height: int = 12) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = 200
    image[..., 1] = 100
    image[..., 2] = 50
    Image.fromarray(image, mode="RGB").save(path)


def test_single_image_inference_writes_outputs(tmp_path, monkeypatch):
    image_path = tmp_path / "sample.jpg"
    _write_test_image(image_path)

    output_dir = tmp_path / "out"
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model:",
                "  name: depth_anything_v2_small",
                "  params:",
                "    load_weights: true",
                f"input_image: {image_path}",
                "output:",
                f"  dir: {output_dir}",
                "visualization:",
                "  cmap: plasma",
            ]
        )
    )

    monkeypatch.setattr(
        "src.pipeline.single_image_inference.build_model_from_config",
        lambda _: _FakeDepthModel(),
    )

    result = run_single_image_inference(str(config_path))

    depth_npy = Path(result["depth_npy"])
    depth_viz = Path(result["depth_viz"])

    assert depth_npy.exists()
    assert depth_viz.exists()

    depth = np.load(depth_npy)
    assert depth.ndim == 2
    assert depth.dtype == np.float32


def test_device_override_is_forwarded(tmp_path, monkeypatch):
    image_path = tmp_path / "sample.jpg"
    _write_test_image(image_path)

    output_dir = tmp_path / "out"
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        "\n".join(
            [
                "model:",
                "  name: depth_anything_v2_small",
                "  params:",
                "    load_weights: true",
                "device: cpu",
                f"input_image: {image_path}",
                "output:",
                f"  dir: {output_dir}",
            ]
        )
    )

    captured = {}

    def _fake_builder(model_cfg):
        captured["config"] = model_cfg
        return _FakeDepthModel()

    monkeypatch.setattr(
        "src.pipeline.single_image_inference.build_model_from_config",
        _fake_builder,
    )

    run_single_image_inference(str(config_path))

    assert captured["config"]["params"]["device"] == "cpu"
