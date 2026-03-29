"""
SMART DEPTH VISION
Real-Time Monocular Spatial Awareness Using YOLOv8 and Deep Depth Estimation
Core Pipeline: Object Detection + Depth Estimation + Hybrid 2D/3D Classification

Hybrid Classification (inspired by team's approach):
- depth_std > HIGH_THRESHOLD  → definitely 3D (rule-based)
- depth_std < LOW_THRESHOLD   → definitely 2D (rule-based)
- in between                  → use trained CNN to decide (learned)

Depth Model: MiDaS DPT_Hybrid (better than Small, lighter than Large)
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from torchvision import models
from PIL import Image
import warnings
warnings.filterwarnings("ignore")
import cv2
import os

# import your functions
# (ensure ye same file ya module me ho)
# from your_file import load_models, process_image


def main():
    print("🚀 Starting Smart Depth Vision Pipeline...\n")

    # ✅ FIXED LINE (5 variables)
    yolo, midas, transform, device, cnn_model = load_models()

    # 👉 image path yahan daal
    img_path = "test.jpg"   # <-- apni image ka path dal

    if not os.path.exists(img_path):
        print(f"❌ Image not found: {img_path}")
        return

    # ✅ process image (cnn_model pass karna important hai)
    result, stats = process_image(
        img_path,
        yolo,
        midas,
        transform,
        device,
        cnn_model=cnn_model
    )

    if result is None:
        print("❌ Processing failed")
        return

    # 👉 output show
    cv2.imshow("Result", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 👉 optional save
    cv2.imwrite("output.jpg", result)

    # 👉 stats print
    print("\n📊 Detection Stats:")
    for s in stats:
        print(s)


if __name__ == "__main__":
    main()


# ─────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.35

# Hybrid classification thresholds (on 0-1 normalized depth)
DEPTH_HIGH_THRESHOLD = 0.08   # above this → definitely 3D
DEPTH_LOW_THRESHOLD  = 0.025  # below this → definitely 2D
# between them → CNN decides

# MiDaS variant — DPT_Hybrid is best balance of speed and quality
MIDAS_VARIANT = "DPT_Hybrid"

# Path to trained CNN model — update if using custom trained model
CNN_MODEL_PATH = None  # set to path like "results/model/best_model.pth"


# ─────────────────────────────────────────
#  CNN MODEL — Same MobileNetV2 architecture
# ─────────────────────────────────────────
class DepthAwareClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        base = models.mobilenet_v2(weights=None)
        old_conv = base.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=4,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )
        base.features[0][0] = new_conv
        in_features = base.classifier[1].in_features
        base.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        self.model = base

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────
#  LOAD MODELS
# ─────────────────────────────────────────
def load_models():
    """Load YOLOv8, MiDaS DPT_Hybrid and optional CNN classifier."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [Device] Using: {device}")

    # YOLOv8m
    print("  [YOLOv8] Loading YOLOv8m...")
    yolo = YOLO("yolov8m.pt")

    # MiDaS DPT_Hybrid — better than Small, runs well on RTX 4050
    print(f"  [MiDaS] Loading {MIDAS_VARIANT}...")
    midas = torch.hub.load("intel-isl/MiDaS", MIDAS_VARIANT, trust_repo=True)
    midas.to(device)
    midas.eval()

    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = midas_transforms.dpt_transform  # DPT transform for DPT models

    # Optional CNN classifier
    cnn_model = None
    if CNN_MODEL_PATH is not None:
        try:
            import os
            if os.path.exists(CNN_MODEL_PATH):
                print(f"  [CNN] Loading trained classifier from {CNN_MODEL_PATH}...")
                cnn_model = DepthAwareClassifier(num_classes=2).to(device)
                cnn_model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=device))
                cnn_model.eval()
                print("  [CNN] Classifier loaded successfully!")
            else:
                print(f"  [CNN] Model not found at {CNN_MODEL_PATH} — using rule-based only")
        except Exception as e:
            print(f"  [CNN] Could not load classifier: {e} — using rule-based only")

    print("  [Models] All models loaded successfully!\n")
    return yolo, midas, transform, device, cnn_model


# ─────────────────────────────────────────
#  DEPTH ESTIMATION
# ─────────────────────────────────────────
def estimate_depth(rgb_image, midas, transform, device):
    """Estimate depth using MiDaS DPT_Hybrid."""
    img_rgb = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = F.interpolate(
            prediction.unsqueeze(1),
            size=rgb_image.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy()

    # Normalize to 0-1 range (consistent with hybrid thresholds)
    depth_min, depth_max = depth.min(), depth.max()
    if depth_max - depth_min > 0:
        depth_normalized_01 = (depth - depth_min) / (depth_max - depth_min)
    else:
        depth_normalized_01 = np.zeros_like(depth)

    # Also create 0-255 version for visualization
    depth_vis = (depth_normalized_01 * 255).astype(np.uint8)

    return depth_normalized_01.astype(np.float32), depth_vis


# ─────────────────────────────────────────
#  CNN CROP CLASSIFIER
# ─────────────────────────────────────────
def classify_crop_cnn(rgb_crop, depth_crop, cnn_model, device, img_size=224):
    """Run CNN classifier on a single object crop."""
    # Resize
    rgb_r  = cv2.resize(rgb_crop, (img_size, img_size))
    dep_r  = cv2.resize(depth_crop, (img_size, img_size))

    # To tensor
    rgb_t = torch.from_numpy(rgb_r.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean  = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std   = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    rgb_t = (rgb_t - mean) / std

    dep_t = torch.from_numpy(dep_r.astype(np.float32)).unsqueeze(0)
    dep_t = (dep_t - 0.5) / 0.5

    x = torch.cat([rgb_t, dep_t], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        out = cnn_model(x)
        prob = torch.softmax(out, dim=1)[0]

    pred_idx  = prob.argmax().item()
    pred_conf = prob[pred_idx].item()
    label     = "3D" if pred_idx == 1 else "2D"
    return label, pred_conf


# ─────────────────────────────────────────
#  HYBRID 2D/3D CLASSIFICATION
# ─────────────────────────────────────────
def classify_2d_or_3d(depth_map, box,
                       cnn_model=None, device=None,
                       rgb_crop=None,
                       high_thresh=DEPTH_HIGH_THRESHOLD,
                       low_thresh=DEPTH_LOW_THRESHOLD):
    """
    HYBRID Classification — combines rule-based depth analysis with CNN.

    Three zones:
    1. depth_std > high_thresh → DEFINITELY 3D (rule-based, fast)
    2. depth_std < low_thresh  → DEFINITELY 2D (rule-based, fast)
    3. In between              → CNN decides (learned, accurate for edge cases)

    This is the key improvement over simple threshold approach.
    CNN handles ambiguous cases that a single threshold cannot.
    """
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

    h, w = depth_map.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    depth_patch = depth_map[y1:y2, x1:x2]

    if depth_patch.size == 0:
        return "2D", 0.0, 0.0, "rule"

    std_val = float(np.std(depth_patch))

    # Zone 1 — Clearly 3D
    if std_val > high_thresh:
        label      = "3D"
        confidence = min(99.0, std_val * 5 * 100)
        method     = "rule-3D"
        return label, std_val, confidence, method

    # Zone 2 — Clearly 2D
    if std_val < low_thresh:
        label      = "2D"
        confidence = min(99.0, (low_thresh - std_val) * 40 * 100)
        method     = "rule-2D"
        return label, std_val, confidence, method

    # Zone 3 — Ambiguous — use CNN if available
    if cnn_model is not None and rgb_crop is not None and device is not None:
        depth_crop = depth_patch
        rgb_c      = rgb_crop[y1:y2, x1:x2]
        if rgb_c.size > 0 and depth_crop.size > 0:
            label, conf = classify_crop_cnn(rgb_c, depth_crop, cnn_model, device)
            method = "cnn"
            return label, std_val, conf * 100, method

    # Fallback — midpoint rule if no CNN
    label      = "3D" if std_val > (high_thresh + low_thresh) / 2 else "2D"
    confidence = 60.0
    method     = "rule-mid"
    return label, std_val, confidence, method


# ─────────────────────────────────────────
#  MAIN PROCESSING FUNCTION
# ─────────────────────────────────────────
def process_image(rgb_path, yolo, midas, transform, device,
                  depth_path=None, cnn_model=None, threshold=None):
    """
    Full pipeline for one image.
    Supports hybrid classification when CNN model is provided.
    """
    img = cv2.imread(str(rgb_path))
    if img is None:
        print(f"  [Warning] Could not load image: {rgb_path}")
        return None, []

    h, w = img.shape[:2]

    # Step 1: YOLO Detection
    yolo_results = yolo(img, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
    boxes = yolo_results.boxes

    # Step 2: MiDaS Depth Estimation
    depth_raw, depth_vis = estimate_depth(img, midas, transform, device)
    depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

    output_img = img.copy()
    stats = []

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            coords     = box.xyxy[0].cpu().numpy()
            cls_id     = int(box.cls[0].cpu().numpy())
            conf       = float(box.conf[0].cpu().numpy())
            class_name = yolo.names[cls_id]

            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), \
                              int(coords[2]), int(coords[3])

            # Step 3: Hybrid 2D/3D Classification
            label_3d, std_val, confidence, method = classify_2d_or_3d(
                depth_raw, coords,
                cnn_model=cnn_model,
                device=device,
                rgb_crop=img
            )

            color = (0, 255, 0) if label_3d == "3D" else (0, 0, 255)

            cv2.rectangle(output_img, (x1, y1), (x2, y2), color, 2)

            text_top = f"{class_name} [{label_3d}]"
            text_bot = f"conf:{conf:.2f} std:{std_val:.3f} [{method}]"

            (tw1, _), _ = cv2.getTextSize(text_top, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            (tw2, _), _ = cv2.getTextSize(text_bot, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            box_w   = max(tw1, tw2) + 10
            label_y = y1 - 44 if y1 > 50 else y2 + 44

            cv2.rectangle(output_img, (x1, label_y),
                          (x1 + box_w, label_y + 44), color, -1)
            cv2.putText(output_img, text_top, (x1+4, label_y+16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv2.putText(output_img, text_bot, (x1+4, label_y+34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

            cv2.rectangle(depth_colormap, (x1,y1),(x2,y2), color, 2)
            cv2.putText(depth_colormap, label_3d, (x1+3, y1-7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            stats.append({
                "class":          class_name,
                "dimension":      label_3d,
                "yolo_conf":      round(conf, 3),
                "depth_std":      round(std_val, 4),
                "dim_confidence": round(confidence, 1),
                "method":         method,
                "bbox":           [x1, y1, x2, y2]
            })

    # Side-by-side layout
    header_h   = 30
    rgb_header = np.zeros((header_h, w, 3), dtype=np.uint8)
    dep_header = np.zeros((header_h, w, 3), dtype=np.uint8)

    cv2.putText(rgb_header, "RGB + YOLOv8m + Hybrid 2D/3D Classifier",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    cv2.putText(dep_header, "MiDaS DPT_Hybrid Depth Map",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    left_panel  = np.vstack([rgb_header, output_img])
    right_panel = np.vstack([dep_header, depth_colormap])

    if depth_path is not None:
        gt_depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
        if gt_depth is not None:
            gt_norm  = cv2.normalize(gt_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            gt_color = cv2.applyColorMap(gt_norm, cv2.COLORMAP_JET)
            gt_color = cv2.resize(gt_color, (w, h))
            gt_header = np.zeros((header_h, w, 3), dtype=np.uint8)
            cv2.putText(gt_header, "Ground Truth Depth",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            gt_panel = np.vstack([gt_header, gt_color])
            result_image = np.hstack([left_panel, right_panel, gt_panel])
        else:
            result_image = np.hstack([left_panel, right_panel])
    else:
        result_image = np.hstack([left_panel, right_panel])

    return result_image, stats
