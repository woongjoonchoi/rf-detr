
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from typing import Dict, Tuple, Optional

def _box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    x_c, y_c, w, h = x.unbind(-1)
    w = w.clamp(min=0.0)
    h = h.clamp(min=0.0)
    b = [x_c - 0.5 * w, y_c - 0.5 * h, x_c + 0.5 * w, y_c + 0.5 * h]
    return torch.stack(b, dim=-1)

class RFDETRResizeTo(nn.Module):
    def __init__(self, target_hw: Tuple[int, int], antialias: bool = True) -> None:
        super().__init__()
        self.target_h = int(target_hw[0])
        self.target_w = int(target_hw[1])
        self.antialias = bool(antialias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: NCHW in [0,1] float
        if torch.onnx.is_in_onnx_export():
            return F.interpolate(
                x,
                size=(self.target_h, self.target_w),
                mode="bilinear",
                align_corners=False,
                antialias=False,
            )
        return F.interpolate(
            x,
            size=(self.target_h, self.target_w),
            mode="bilinear",
            align_corners=False,
            antialias=self.antialias,
        )


class RFDETRPreprocess(nn.Module):
    def __init__(self, target_hw: Tuple[int, int], normalize: bool = False,
                 mean: Optional[Tuple[float, float, float]] = None,
                 std: Optional[Tuple[float, float, float]] = None,
                 antialias: bool = True,
                 out_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.resize = RFDETRResizeTo(target_hw, antialias=antialias)
        self.normalize = normalize
        self.out_dtype = out_dtype
        if mean is None:
            mean = (0.485, 0.456, 0.406)
        if std is None:
            std = (0.229, 0.224, 0.225)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expect x as NCHW uint8 or float in [0,255] or [0,1]
        if x.dtype == torch.uint8:
            x = x.to(torch.float32) / 255.0
        elif x.dtype != torch.float32:
            x = x.to(torch.float32)
        x = self.resize(x)
        if self.normalize:
            x = (x - self.mean) / self.std
        if x.dtype != self.out_dtype:
            x = x.to(self.out_dtype)
        return x


class RFDETRPostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, num_select=300) -> None:
        super().__init__()
        self.num_select = num_select

    def forward(self, outputs: Dict[str, torch.Tensor], target_sizes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        flat = prob.view(out_logits.shape[0], -1)
        topk_values, topk_indexes = flat.topk(self.num_select, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        boxes = _box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        # Return order: (boxes_abs, scores, labels)
        return boxes, scores, labels

class RFDETREndToEnd(nn.Module):
    """Wrap RF-DETR model with preprocessing for TorchScript/Tracing.

    Forward signature expects NCHW tensor (uint8 or float) and returns the
    underlying model output.
    """

    def __init__(self, model: nn.Module, target_hw: Tuple[int, int] = (640, 640),
                 normalize: bool = False, num_select: int = 300,
                 antialias: bool = True,
                 out_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.pre = RFDETRPreprocess(target_hw, normalize=normalize, antialias=antialias, out_dtype=out_dtype)
        self.post = RFDETRPostProcess(num_select=num_select)
        self.model = model
        # Persist default input size (H,W) inside the module so TorchScript stores it
        self.register_buffer("default_sizes", torch.tensor([target_hw[0], target_hw[1]], dtype=torch.float32))
        # Resolve call method and target for robustness
        method, target = self._resolve_callable(model)
        self._call_method = method
        self._call_target = target
        self.num_select = int(num_select)

    def _resolve_callable(self, m: object) -> Tuple[str, object]:
        # Prefer forward, then __call__, then predict/infer; traverse common wrappers
        if hasattr(m, "forward"):
            return ("forward", m)
        if callable(m):
            return ("call", m)
        for name in ("model", "module", "net"):
            if hasattr(m, name):
                sub = getattr(m, name)
                meth, tgt = self._resolve_callable(sub)
                if meth:
                    return (meth, tgt)
        for name in ("predict", "infer", "inference"):
            if hasattr(m, name):
                return (name, m)
        # fallback to call; will raise later if not callable
        return ("call", m)

    def forward(self, batch: torch.Tensor, sizes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # batch: NCHW uint8/float, sizes: [B,2] where each row is (H,W)
        # Ensure sizes dtype/device
        if sizes.dtype != torch.float32:
            sizes = sizes.to(torch.float32)
        if sizes.device != batch.device:
            sizes = sizes.to(batch.device)

        # Ensure preprocess buffers/params are on batch device
        pre_dev = None
        try:
            pre_dev = next(self.pre.buffers()).device
        except StopIteration:
            try:
                pre_dev = next(self.pre.parameters()).device
            except StopIteration:
                pre_dev = batch.device
        if pre_dev != batch.device:
            self.pre.to(batch.device)
        # Preprocess (resize + optional normalize)
        batch = self.pre(batch)
        
        # Use resolved method/target
        method = self._call_method
        tgt = self._call_target
        if method == "forward":
            out = tgt.forward(batch)  # type: ignore[attr-defined]
        elif method == "call":
            out = tgt(batch)  # type: ignore[operator]
        else:
            fn = getattr(tgt, method)
            out = fn(batch)

        return self.post(out, sizes)
