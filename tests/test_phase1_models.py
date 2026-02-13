import torch

from src.models import build_model, build_model_from_config
from src.models.reference.depth_anything_v2 import DepthAnythingV2ReferenceModel
from src.models.reference.midas_dpt import MidasDPTLargeReferenceModel


class _FakeDepthAnythingProcessor:
    def __call__(self, images, return_tensors="pt"):
        batch_size = len(images)
        return {"pixel_values": torch.ones((batch_size, 3, 16, 16), dtype=torch.float32)}


class _FakeDepthAnythingModel(torch.nn.Module):
    def forward(self, pixel_values):
        batch_size = pixel_values.shape[0]
        predicted_depth = torch.ones((batch_size, 16, 16), dtype=torch.float32)
        return type("DepthOutput", (), {"predicted_depth": predicted_depth})


class _FakeMidasModel(torch.nn.Module):
    def forward(self, input_batch):
        return torch.ones((1, 16, 16), dtype=torch.float32, device=input_batch.device)


def _fake_midas_transform(np_image):
    return torch.ones((1, 3, 16, 16), dtype=torch.float32)


def test_depth_anything_wrapper_predict_shape(monkeypatch):
    monkeypatch.setattr(
        DepthAnythingV2ReferenceModel,
        "_load_pipeline",
        lambda self: (_FakeDepthAnythingProcessor(), _FakeDepthAnythingModel()),
    )

    model = DepthAnythingV2ReferenceModel(load_weights=True, device="cpu")
    batch = torch.rand(2, 3, 24, 20)
    pred = model.predict(batch)

    assert pred.shape == (2, 1, 24, 20)
    assert pred.dtype == torch.float32


def test_midas_wrapper_predict_shape(monkeypatch):
    monkeypatch.setattr(
        MidasDPTLargeReferenceModel,
        "_load_pipeline",
        lambda self: (_FakeMidasModel(), _fake_midas_transform),
    )

    model = MidasDPTLargeReferenceModel(load_weights=True, device="cpu")
    batch = torch.rand(2, 3, 30, 18)
    pred = model.predict(batch)

    assert pred.shape == (2, 1, 30, 18)
    assert pred.dtype == torch.float32


def test_build_model_from_config_depth_anything(monkeypatch):
    monkeypatch.setattr(
        DepthAnythingV2ReferenceModel,
        "_load_pipeline",
        lambda self: (_FakeDepthAnythingProcessor(), _FakeDepthAnythingModel()),
    )

    model = build_model_from_config(
        {
            "name": "depth_anything_v2_small",
            "params": {
                "device": "cpu",
                "load_weights": True,
            },
        }
    )

    assert isinstance(model, DepthAnythingV2ReferenceModel)


def test_build_model_from_config_midas_model_name_param(monkeypatch):
    monkeypatch.setattr(
        MidasDPTLargeReferenceModel,
        "_load_pipeline",
        lambda self: (_FakeMidasModel(), _fake_midas_transform),
    )

    model = build_model_from_config(
        {
            "name": "midas_dpt_large",
            "params": {
                "model_name": "DPT_Large",
                "device": "cpu",
                "load_weights": True,
            },
        }
    )

    assert isinstance(model, MidasDPTLargeReferenceModel)


def test_build_model_unknown_name_raises():
    try:
        build_model("not_real_model")
    except ValueError as exc:
        assert "Unknown model" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unknown model name")


def test_predict_raises_when_weights_not_loaded():
    model = MidasDPTLargeReferenceModel(load_weights=False)
    batch = torch.rand(1, 3, 12, 12)

    try:
        model.predict(batch)
    except RuntimeError as exc:
        assert "load_weights=True" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError when model weights are not loaded")
