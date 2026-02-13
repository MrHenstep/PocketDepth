from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.base import DepthModel, ModelMetadata, TensorLike


class DepthAnythingV2ReferenceModel(DepthModel):
    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "auto",
        load_weights: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.model_id = model_id
        self.processor = None
        self.model = None
        if load_weights:
            self.processor, self.model = self._load_pipeline()

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="depth_anything_v2",
            family="reference",
            source=self.model_id,
            default_input_size=(518, 518),
        )

    def _load_pipeline(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(self.model_id)
        model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        model = model.to(self.device)
        model.eval()
        return processor, model

    def predict(self, images: TensorLike) -> torch.Tensor:
        if self.processor is None or self.model is None:
            raise RuntimeError("Model weights not loaded. Set load_weights=True.")

        batch = self._to_tensor_bchw(images)
        original_h, original_w = batch.shape[-2], batch.shape[-1]
        np_images = list(self._to_uint8_numpy_images(batch))

        inputs = self.processor(images=np_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted = outputs.predicted_depth

        if predicted.ndim == 3:
            predicted = predicted.unsqueeze(1)

        predicted = F.interpolate(
            predicted,
            size=(original_h, original_w),
            mode="bicubic",
            align_corners=False,
        )
        return predicted.float().cpu()
