from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import warnings

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, CLIPModel, CLIPProcessor

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics"))
from ultralytics import YOLO

from smart_depth_vision.config import LiveDemoConfig


@dataclass
class ModelBundle:
    yolo: YOLO
    depth_model: object
    depth_processor: object
    clip_model: CLIPModel | None
    clip_processor: CLIPProcessor | None
    device: torch.device
    depth_backend: str


def _load_depth_anything(config: LiveDemoConfig, device: torch.device) -> tuple[object, object, str]:
    processor = AutoImageProcessor.from_pretrained(
        config.models.depth_model_name,
        use_fast=True,
        local_files_only=True,
    )
    model = AutoModelForDepthEstimation.from_pretrained(
        config.models.depth_model_name,
        local_files_only=True,
    ).to(device)
    model.eval()
    return processor, model, "depth_anything_v2"


def _load_midas(device: torch.device) -> tuple[object, object, str]:
    model = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid", trust_repo=True)
    model.to(device)
    model.eval()
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    processor = midas_transforms.dpt_transform
    return processor, model, "midas_dpt_hybrid"


def _load_fallback_depth() -> tuple[object, object, str]:
    # A deterministic offline fallback keeps the full pipeline usable when
    # pretrained depth backends are unavailable in the local cache.
    def fallback_depth(frame_rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (0, 0), 3.0)
        edge_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        edge_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(edge_x, edge_y)
        edge_mag = cv2.GaussianBlur(edge_mag, (0, 0), 2.0)
        edge_norm = cv2.normalize(edge_mag, None, 0.0, 1.0, cv2.NORM_MINMAX)

        height = gray.shape[0]
        vertical = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
        depth_hint = 0.55 * vertical + 0.45 * (1.0 - edge_norm)
        return np.clip(depth_hint, 0.0, 1.0).astype(np.float32)

    return fallback_depth, None, "offline_gradient_baseline"


def load_models(config: LiveDemoConfig, yolo_weights: str) -> ModelBundle:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    yolo = YOLO(yolo_weights)
    if torch.cuda.is_available():
        yolo.to("cuda")

    try:
        depth_processor, depth_model, depth_backend = _load_depth_anything(config, device)
    except Exception as depth_anything_error:
        warnings.warn(
            "Depth Anything V2 is unavailable in the local environment. "
            f"Falling back to alternative depth backends. Details: {depth_anything_error}",
            RuntimeWarning,
        )
        try:
            depth_processor, depth_model, depth_backend = _load_midas(device)
        except Exception as midas_error:
            warnings.warn(
                "MiDaS DPT Hybrid is also unavailable. "
                f"Using offline gradient-depth fallback instead. Details: {midas_error}",
                RuntimeWarning,
            )
            depth_processor, depth_model, depth_backend = _load_fallback_depth()

    clip_model = None
    clip_processor = None
    if config.models.enable_clip:
        try:
            clip_model = CLIPModel.from_pretrained(
                config.models.clip_model_name,
                local_files_only=True,
            ).to(device)
            clip_processor = CLIPProcessor.from_pretrained(
                config.models.clip_model_name,
                local_files_only=True,
            )
            clip_model.eval()
            for parameter in clip_model.parameters():
                parameter.requires_grad = False
        except Exception as clip_error:
            warnings.warn(
                "CLIP weights are not available in the local cache. "
                f"Semantic refinement will be disabled. Details: {clip_error}",
                RuntimeWarning,
            )
            clip_model = None
            clip_processor = None

    return ModelBundle(
        yolo=yolo,
        depth_model=depth_model,
        depth_processor=depth_processor,
        clip_model=clip_model,
        clip_processor=clip_processor,
        device=device,
        depth_backend=depth_backend,
    )
