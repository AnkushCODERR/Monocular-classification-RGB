from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from smart_depth_vision.config import ThresholdConfig


@dataclass
class DimensionDecision:
    label: str
    confidence: float
    score_3d: float
    depth_std: float
    plane_rmse: float
    center_border_delta: float
    clip_3d_bias: float
    method: str


@dataclass
class LivingDecision:
    label: str
    confidence: float
    living_score: float


@dataclass
class SemanticDecision:
    label: str
    confidence: float


def _normalize_feature(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def fit_plane_rmse(depth_patch: np.ndarray) -> float:
    h, w = depth_patch.shape
    if h < 4 or w < 4:
        return 0.0

    ys, xs = np.mgrid[0:h, 0:w]
    design = np.stack([xs.reshape(-1), ys.reshape(-1), np.ones(h * w)], axis=1)
    values = depth_patch.reshape(-1)
    coeffs, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    fitted = design @ coeffs
    residual = values - fitted
    return float(np.sqrt(np.mean(np.square(residual))))


def center_border_depth_delta(depth_patch: np.ndarray) -> float:
    h, w = depth_patch.shape
    if h < 6 or w < 6:
        return 0.0

    cy1, cy2 = h // 4, (3 * h) // 4
    cx1, cx2 = w // 4, (3 * w) // 4
    center = depth_patch[cy1:cy2, cx1:cx2]

    mask = np.ones_like(depth_patch, dtype=bool)
    mask[cy1:cy2, cx1:cx2] = False
    border = depth_patch[mask]
    if center.size == 0 or border.size == 0:
        return 0.0

    return float(abs(center.mean() - border.mean()))


class CLIPReasoner:
    def __init__(self, clip_model, clip_processor, device) -> None:
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.device = device
        self.prompt_groups = {
            "objects": [
                "a person",
                "a chair",
                "a pillow or cushion",
                "a smartphone",
                "a laptop",
                "a monitor or computer screen",
                "a television",
                "a book",
                "a bottle",
                "a cup or mug",
                "a refrigerator",
                "a bag or backpack",
            ],
            "dimension_3d": [
                "a real three dimensional object in front of the camera",
                "a physical object in the scene",
                "a real object with volume and depth",
            ],
            "dimension_2d": [
                "a flat image of an object on a screen",
                "a printed picture or poster of an object",
                "a two dimensional representation of an object",
            ],
            "living": [
                "a living organism",
                "a person or animal",
                "a living being",
            ],
            "nonliving": [
                "a non living object",
                "an inanimate thing",
                "a machine or furniture item",
            ],
        }
        self._text_cache: dict[str, torch.Tensor] = {}

    def _encode_text_group(self, key: str) -> torch.Tensor:
        if key in self._text_cache:
            return self._text_cache[key]

        prompts = self.prompt_groups[key]
        inputs = self.clip_processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            features = self.clip_model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        pooled = features.mean(dim=0)
        pooled = pooled / pooled.norm()
        self._text_cache[key] = pooled
        return pooled

    def analyze_crop(self, crop_bgr: np.ndarray) -> tuple[float, float]:
        rgb_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.clip_processor(images=rgb_crop, return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        image_features = image_features.squeeze(0)

        three_d_score = torch.matmul(image_features, self._encode_text_group("dimension_3d")).item()
        two_d_score = torch.matmul(image_features, self._encode_text_group("dimension_2d")).item()
        living_score = torch.matmul(image_features, self._encode_text_group("living")).item()
        nonliving_score = torch.matmul(image_features, self._encode_text_group("nonliving")).item()

        dim_prob = torch.softmax(torch.tensor([two_d_score, three_d_score]) * 8.0, dim=0)[1].item()
        living_prob = torch.softmax(torch.tensor([nonliving_score, living_score]) * 8.0, dim=0)[1].item()
        return float(dim_prob), float(living_prob)

    def classify_object_label(self, crop_bgr: np.ndarray) -> SemanticDecision:
        rgb_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.clip_processor(images=rgb_crop, return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        image_features = image_features.squeeze(0)

        prompts = self.prompt_groups["objects"]
        text_features = []
        for prompt in prompts:
            group_key = f"object::{prompt}"
            if group_key not in self._text_cache:
                text_inputs = self.clip_processor(text=[prompt], return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    features = self.clip_model.get_text_features(**text_inputs)
                features = features / features.norm(dim=-1, keepdim=True)
                self._text_cache[group_key] = features.squeeze(0)
            text_features.append(self._text_cache[group_key])

        text_tensor = torch.stack(text_features, dim=0)
        scores = torch.matmul(text_tensor, image_features)
        best_index = int(scores.argmax().item())
        probs = torch.softmax(scores * 8.0, dim=0)
        return SemanticDecision(label=prompts[best_index], confidence=float(probs[best_index].item()))


class FusionReasoner:
    def __init__(self, thresholds: ThresholdConfig, clip_reasoner: CLIPReasoner | None) -> None:
        self.thresholds = thresholds
        self.clip_reasoner = clip_reasoner

    def classify_dimension(self, frame_bgr: np.ndarray, depth_map: np.ndarray, bbox: tuple[int, int, int, int]) -> DimensionDecision:
        x1, y1, x2, y2 = bbox
        depth_patch = depth_map[y1:y2, x1:x2]
        if depth_patch.size == 0:
            return DimensionDecision("2D", 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, "empty")

        depth_std = float(np.std(depth_patch))
        plane_rmse = fit_plane_rmse(depth_patch)
        delta = center_border_depth_delta(depth_patch)

        std_score = _normalize_feature(depth_std, self.thresholds.depth_std_low, self.thresholds.depth_std_high)
        plane_score = _normalize_feature(plane_rmse, self.thresholds.plane_rmse_low, self.thresholds.plane_rmse_high)
        delta_score = _normalize_feature(delta, self.thresholds.center_border_delta_low, self.thresholds.center_border_delta_high)

        clip_3d_bias = 0.5
        method = "depth-fusion"
        crop = frame_bgr[y1:y2, x1:x2]
        if self.clip_reasoner is not None and crop.size > 0 and min(crop.shape[:2]) >= 72:
            clip_3d_bias, _ = self.clip_reasoner.analyze_crop(crop)
            method = "depth-clip-fusion"

        score_3d = 0.45 * std_score + 0.35 * plane_score + 0.10 * delta_score + 0.10 * clip_3d_bias
        label = "3D" if score_3d >= 0.5 else "2D"
        confidence = 0.5 + abs(score_3d - 0.5)

        return DimensionDecision(
            label=label,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            score_3d=score_3d,
            depth_std=depth_std,
            plane_rmse=plane_rmse,
            center_border_delta=delta,
            clip_3d_bias=clip_3d_bias,
            method=method,
        )

    def classify_living(
        self,
        object_name: str,
        crop_bgr: np.ndarray | None = None,
        force_nonliving: bool = False,
    ) -> LivingDecision:
        if force_nonliving:
            return LivingDecision(
                label="non-living",
                confidence=0.98,
                living_score=0.02,
            )

        heuristic_living = {"person", "dog", "cat", "bird", "horse", "sheep", "cow"}
        heuristic_nonliving = {
            "cell phone",
            "smartphone",
            "phone",
            "laptop",
            "monitor",
            "monitor or computer screen",
            "television",
            "tv",
            "chair",
            "pillow or cushion",
            "book",
            "bottle",
            "cup or mug",
            "refrigerator",
            "bag or backpack",
        }
        if object_name in heuristic_living:
            base_label = "living"
            base_score = 0.85
        elif object_name in heuristic_nonliving:
            base_label = "non-living"
            base_score = 0.95
        else:
            base_label = "non-living"
            base_score = 0.65

        if self.clip_reasoner is not None and crop_bgr is not None and crop_bgr.size > 0 and min(crop_bgr.shape[:2]) >= 72:
            _, living_prob = self.clip_reasoner.analyze_crop(crop_bgr)
            label = "living" if living_prob >= 0.5 else "non-living"
            confidence = 0.5 + abs(living_prob - 0.5)
            return LivingDecision(label=label, confidence=float(confidence), living_score=living_prob)

        return LivingDecision(
            label=base_label,
            confidence=base_score,
            living_score=base_score if base_label == "living" else 1.0 - base_score,
        )

    def refine_object_name(self, object_name: str, crop_bgr: np.ndarray | None = None) -> SemanticDecision:
        fallback = SemanticDecision(label=object_name.replace("_", " "), confidence=0.5)
        if self.clip_reasoner is None or crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 72:
            return fallback

        semantic = self.clip_reasoner.classify_object_label(crop_bgr)
        suspicious_yolo = {
            "refrigerator",
            "oven",
            "microwave",
            "toaster",
            "sink",
        }

        if object_name in suspicious_yolo and semantic.confidence >= 0.35:
            return semantic

        if semantic.confidence >= 0.55:
            return semantic

        return fallback
