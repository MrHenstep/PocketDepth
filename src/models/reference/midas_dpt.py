from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.base import DepthModel, ModelMetadata, TensorLike


class MidasDPTLargeReferenceModel(DepthModel):
    def __init__(
        self,
        model_name: str = "DPT_Large",
        device: str = "auto",
        load_weights: bool = True,
    ) -> None:
        super().__init__(device=device)
        self.model_name = model_name
        self.model = None
        self.transform = None
        if load_weights:
            self.model, self.transform = self._load_pipeline()

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="midas_dpt_large",
            family="reference",
            source=f"intel-isl/MiDaS:{self.model_name}",
            default_input_size=(384, 384),
        )

    def _load_pipeline(self):
        model = torch.hub.load("intel-isl/MiDaS", self.model_name)
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        transform = transforms.dpt_transform

        model.to(self.device)
        model.eval()
        return model, transform

    def predict(self, images: TensorLike) -> torch.Tensor:
        if self.model is None or self.transform is None:
            raise RuntimeError("Model weights not loaded. Set load_weights=True.")

        batch = self._to_tensor_bchw(images)
        out_h, out_w = batch.shape[-2], batch.shape[-1]

        depth_maps = []
        for np_image in self._to_uint8_numpy_images(batch):
            transformed = self.transform(np_image)
            if transformed.ndim == 3:
                transformed = transformed.unsqueeze(0)
            transformed = transformed.to(self.device)

            with torch.no_grad():
                prediction = self.model(transformed)

            if prediction.ndim == 2:
                prediction = prediction.unsqueeze(0).unsqueeze(0)
            elif prediction.ndim == 3:
                prediction = prediction.unsqueeze(1)

            prediction = F.interpolate(
                prediction,
                size=(out_h, out_w),
                mode="bicubic",
                align_corners=False,
            )
            depth_maps.append(prediction[0])

        return torch.stack(depth_maps, dim=0).float().cpu()
