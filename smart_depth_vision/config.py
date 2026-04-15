from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    yolo_weights: str = "yolov8n.pt"
    depth_model_name: str = "depth-anything/Depth-Anything-V2-Small-hf"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    enable_clip: bool = True
    clip_min_crop_size: int = 72


@dataclass
class ThresholdConfig:
    detection_confidence: float = 0.35
    depth_std_low: float = 0.018
    depth_std_high: float = 0.045
    plane_rmse_low: float = 0.006
    plane_rmse_high: float = 0.018
    center_border_delta_low: float = 0.010
    center_border_delta_high: float = 0.035
    min_box_area_ratio: float = 0.012


@dataclass
class DisplayConfig:
    display_width: int = 1440
    camera_width: int = 960
    camera_height: int = 540
    window_title: str = "Smart Depth Vision"


@dataclass
class RuntimeConfig:
    webcam_index: int = 0
    process_every_n: int = 2
    save_dir: str = "results/webcam"


@dataclass
class LiveDemoConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def resolve_yolo_weights(self, project_root: Path) -> str:
        preferred = project_root / self.models.yolo_weights
        if preferred.exists():
            return str(preferred)
        return self.models.yolo_weights

    def resolve_save_dir(self, project_root: Path) -> Path:
        save_dir = Path(self.runtime.save_dir)
        if save_dir.is_absolute():
            return save_dir
        return project_root / save_dir
