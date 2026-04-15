from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from smart_depth_vision.config import LiveDemoConfig
from smart_depth_vision.models import load_models
from smart_depth_vision.reasoning import CLIPReasoner, FusionReasoner
from smart_depth_vision.visualization import draw_detection, draw_hud, draw_panel_title


@dataclass
class FrameResult:
    annotated_rgb: np.ndarray
    depth_colormap: np.ndarray
    combined: np.ndarray
    detections: list[dict]
    fps: float


class SmartDepthPipeline:
    def __init__(self, config: LiveDemoConfig, project_root: Path) -> None:
        self.config = config
        self.project_root = Path(project_root)
        weights = config.resolve_yolo_weights(self.project_root)
        self.models = load_models(config, weights)
        self.clip_reasoner = None
        if self.models.clip_model is not None and self.models.clip_processor is not None:
            self.clip_reasoner = CLIPReasoner(
                self.models.clip_model,
                self.models.clip_processor,
                self.models.device,
            )
        self.reasoner = FusionReasoner(config.thresholds, self.clip_reasoner)
        self.last_processed_at = time.time()
        self.last_fps = 0.0

    def estimate_depth(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.models.depth_backend == "depth_anything_v2":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)

            inputs = self.models.depth_processor(images=pil_img, return_tensors="pt")
            inputs = {
                key: value.to(self.models.device)
                for key, value in inputs.items()
                if isinstance(value, torch.Tensor)
            }

            with torch.no_grad():
                outputs = self.models.depth_model(**inputs)
                predicted_depth = outputs.predicted_depth

            prediction = F.interpolate(
                predicted_depth.unsqueeze(1),
                size=frame_bgr.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        elif self.models.depth_backend == "midas_dpt_hybrid":
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            input_batch = self.models.depth_processor(frame_rgb).to(self.models.device)
            with torch.no_grad():
                prediction = self.models.depth_model(input_batch)
                prediction = F.interpolate(
                    prediction.unsqueeze(1),
                    size=frame_bgr.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
        else:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            prediction = self.models.depth_model(frame_rgb)
            prediction = torch.from_numpy(prediction)

        depth = prediction.cpu().numpy().astype(np.float32)
        depth_min, depth_max = depth.min(), depth.max()
        if depth_max - depth_min > 1e-8:
            depth_norm = (depth - depth_min) / (depth_max - depth_min)
        else:
            depth_norm = np.zeros_like(depth)
        depth_vis = (depth_norm * 255.0).astype(np.uint8)
        return depth_norm, depth_vis

    def process_frame(self, frame_bgr: np.ndarray, show_depth: bool = True) -> FrameResult:
        depth_map, depth_vis = self.estimate_depth(frame_bgr)
        depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
        annotated = frame_bgr.copy()

        results = self.models.yolo(
            frame_bgr,
            conf=self.config.thresholds.detection_confidence,
            verbose=False,
        )[0]
        boxes = results.boxes
        detections: list[dict] = []

        frame_area = frame_bgr.shape[0] * frame_bgr.shape[1]
        if boxes is not None and len(boxes) > 0:
            candidates: list[dict] = []
            for box in boxes:
                coords = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = [int(v) for v in coords]
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame_bgr.shape[1], x2)
                y2 = min(frame_bgr.shape[0], y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                area_ratio = ((x2 - x1) * (y2 - y1)) / max(frame_area, 1)
                if area_ratio < self.config.thresholds.min_box_area_ratio:
                    continue

                cls_id = int(box.cls[0].cpu().numpy())
                det_conf = float(box.conf[0].cpu().numpy())
                class_name = self.models.yolo.names[cls_id]
                crop = frame_bgr[y1:y2, x1:x2]
                semantic_name = self.reasoner.refine_object_name(class_name, crop)
                candidates.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "crop": crop,
                        "class_name": class_name,
                        "semantic_name": semantic_name,
                        "det_conf": det_conf,
                    }
                )

            screen_like_labels = {
                "cell phone",
                "smartphone",
                "phone",
                "laptop",
                "monitor",
                "monitor or computer screen",
                "television",
                "tv",
            }
            screen_boxes = [
                item["bbox"]
                for item in candidates
                if item["class_name"] in screen_like_labels or item["semantic_name"].label in screen_like_labels
            ]

            for item in candidates:
                x1, y1, x2, y2 = item["bbox"]
                class_name = item["class_name"]
                semantic_name = item["semantic_name"]
                det_conf = item["det_conf"]
                crop = item["crop"]
                inside_screen = self._is_inside_screen(item["bbox"], screen_boxes)

                dimension = self.reasoner.classify_dimension(frame_bgr, depth_map, (x1, y1, x2, y2))
                if inside_screen:
                    dimension.label = "2D"
                    dimension.confidence = max(dimension.confidence, 0.98)
                    dimension.method = f"{dimension.method}+screen-context"

                living = self.reasoner.classify_living(
                    semantic_name.label,
                    crop,
                    force_nonliving=inside_screen or dimension.label == "2D",
                )

                color = (0, 200, 70) if dimension.label == "3D" else (0, 70, 255)
                title = f"{semantic_name.label} [{dimension.label}]"
                subtitle_top = f"living: {living.label} ({living.confidence * 100.0:.0f}%)"
                subtitle_bottom = f"yolo: {class_name} {det_conf:.2f} | std: {dimension.depth_std:.3f}"
                draw_detection(annotated, (x1, y1, x2, y2), title, subtitle_top, subtitle_bottom, color)
                cv2.rectangle(depth_colormap, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    depth_colormap,
                    dimension.label,
                    (x1 + 4, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.48,
                    color,
                    1,
                )

                detections.append(
                    {
                        "object": semantic_name.label,
                        "yolo_object": class_name,
                        "dimension": dimension.label,
                        "dimension_confidence": round(dimension.confidence * 100.0, 1),
                        "living": living.label,
                        "living_confidence": round(living.confidence * 100.0, 1),
                        "yolo_confidence": round(det_conf * 100.0, 1),
                        "semantic_confidence": round(semantic_name.confidence * 100.0, 1),
                        "inside_screen": inside_screen,
                        "depth_std": round(dimension.depth_std, 4),
                        "plane_rmse": round(dimension.plane_rmse, 4),
                        "clip_3d_bias": round(dimension.clip_3d_bias, 4),
                        "method": dimension.method,
                        "bbox": [x1, y1, x2, y2],
                    }
                )

        now = time.time()
        elapsed = max(now - self.last_processed_at, 1e-6)
        self.last_fps = 1.0 / elapsed
        self.last_processed_at = now

        draw_hud(annotated, self.last_fps, str(self.models.device).upper(), len(detections))
        combined = self.build_combined_view(annotated, depth_colormap, show_depth=show_depth)

        return FrameResult(
            annotated_rgb=annotated,
            depth_colormap=depth_colormap,
            combined=combined,
            detections=detections,
            fps=self.last_fps,
        )

    def build_combined_view(self, annotated: np.ndarray, depth_colormap: np.ndarray, show_depth: bool = True) -> np.ndarray:
        if not show_depth:
            return annotated

        panel_width = self.config.display.display_width // 2
        panel_height = int(annotated.shape[0] * panel_width / max(annotated.shape[1], 1))
        left = cv2.resize(annotated, (panel_width, panel_height))
        right = cv2.resize(depth_colormap, (panel_width, panel_height))

        draw_panel_title(left, "RGB Detection + 2D/3D + Living")
        if self.models.depth_backend == "depth_anything_v2":
            depth_title = "Depth Anything V2"
        elif self.models.depth_backend == "midas_dpt_hybrid":
            depth_title = "MiDaS DPT Hybrid"
        else:
            depth_title = "Offline Depth Baseline"
        draw_panel_title(right, depth_title)
        return cv2.hconcat([left, right])

    @staticmethod
    def _is_inside_screen(
        bbox: tuple[int, int, int, int],
        screen_boxes: list[tuple[int, int, int, int]],
    ) -> bool:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        area = max((x2 - x1) * (y2 - y1), 1)

        for sx1, sy1, sx2, sy2 in screen_boxes:
            same_box = abs(sx1 - x1) < 5 and abs(sy1 - y1) < 5 and abs(sx2 - x2) < 5 and abs(sy2 - y2) < 5
            if same_box:
                continue

            if sx1 <= cx <= sx2 and sy1 <= cy <= sy2:
                screen_area = max((sx2 - sx1) * (sy2 - sy1), 1)
                if area < screen_area * 0.8:
                    return True

        return False
