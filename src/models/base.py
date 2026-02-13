from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, Tuple, Union

import numpy as np
import torch

TensorLike = Union[torch.Tensor, np.ndarray]


@dataclass(frozen=True)
class ModelMetadata:
    name: str
    family: str
    source: str
    default_input_size: Tuple[int, int]


class DepthModel(ABC):
    def __init__(self, device: str = "auto") -> None:
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    @property
    @abstractmethod
    def metadata(self) -> ModelMetadata:
        raise NotImplementedError

    @abstractmethod
    def predict(self, images: TensorLike) -> torch.Tensor:
        """
        Run model inference and return a tensor with shape [B, 1, H, W].
        """
        raise NotImplementedError

    @staticmethod
    def _to_tensor_bchw(images: TensorLike) -> torch.Tensor:
        if isinstance(images, np.ndarray):
            tensor = torch.from_numpy(images)
        elif isinstance(images, torch.Tensor):
            tensor = images
        else:
            raise TypeError(f"Unsupported input type: {type(images)}")

        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim != 4:
            raise ValueError("Input must be [C,H,W] or [B,C,H,W].")

        if tensor.shape[1] not in (1, 3):
            if tensor.shape[-1] in (1, 3):
                tensor = tensor.permute(0, 3, 1, 2)
            else:
                raise ValueError("Expected channel dimension to be 1 or 3.")

        return tensor.float()

    @staticmethod
    def _to_uint8_numpy_images(batch: torch.Tensor) -> Iterable[np.ndarray]:
        batch = batch.detach().cpu()
        if batch.max() <= 1.0:
            batch = batch * 255.0
        batch = batch.clamp(0, 255).to(torch.uint8)
        for image in batch:
            if image.shape[0] == 1:
                image = image.repeat(3, 1, 1)
            yield image.permute(1, 2, 0).numpy()
