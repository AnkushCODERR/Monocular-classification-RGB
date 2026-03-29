"""
SMART DEPTH VISION
Real-Time Monocular Spatial Awareness Using YOLOv8 and Deep Depth Estimation
Core Pipeline: Object Detection + Depth Estimation + 2D/3D Classification
Depth Model: DepthAnything V2 (upgraded from MiDaS)
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────
DEPTH_STD_THRESHOLD  = 0.05    # depth std-dev above this → 3D object
CONFIDENCE_THRESHOLD = 0.35   # YOLO detection confidence

# DepthAnything V2 model options:
# "depth-anything/Depth-Anything-V2-Small-hf"  → fastest, ~98MB
# "depth-anything/Depth-Anything-V2-Base-hf"   → balanced, ~390MB
# "depth-anything/Depth-Anything-V2-Large-hf"  → best quality, ~1.3GB
DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"


# ─────────────────────────────────────────
#  LOAD MODELS
# ─────────────────────────────────────────
def load_models():
    """Load YOLOv8 and DepthAnything V2 models onto GPU if available."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [Device] Using: {device}")

    # YOLOv8 - object detection
    print("  [YOLOv8] Loading model...")
    yolo = YOLO("yolov8m.pt")
    if torch.cuda.is_available():
        yolo.to("cuda")

    # DepthAnything V2 - depth estimation
    print(f"  [DepthAnything V2] Loading {DEPTH_MODEL_NAME}...")
    print("  [DepthAnything V2] First time download ~98MB...")
    processor = AutoImageProcessor.from_pretrained(
        DEPTH_MODEL_NAME,
        use_fast=True
    )
    depth_model = AutoModelForDepthEstimation.from_pretrained(
        DEPTH_MODEL_NAME
    ).to(device)

    # Verify GPU
    model_device = next(depth_model.parameters()).device
    print(f"  [DepthAnything V2] Model on: {model_device}")

    depth_model.eval()

    print("  [Models] Both models loaded successfully!\n")
    return yolo, depth_model, processor, device

# ─────────────────────────────────────────
#  DEPTH ESTIMATION — DepthAnything V2
# ─────────────────────────────────────────
def estimate_depth(rgb_image, depth_model, processor, device):
    """
    Given an RGB image (numpy BGR), return normalized depth map.
    Uses DepthAnything V2 instead of MiDaS for better accuracy.

    Returns:
        depth_raw: float32 depth map (H x W)
        depth_normalized: uint8 0-255 depth map for visualization
    """
    # Convert BGR to RGB PIL image
    img_rgb = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # Prepare inputs
    inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() 
          if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        outputs = depth_model(**inputs)
        predicted_depth = outputs.predicted_depth

    # Resize to original image size
    prediction = F.interpolate(
        predicted_depth.unsqueeze(1),
        size=rgb_image.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    depth = prediction.cpu().numpy().astype(np.float32)

    # Normalize to 0-255 for visualization
    depth_min, depth_max = depth.min(), depth.max()
    if depth_max - depth_min > 0:
        depth_normalized = (depth - depth_min) / (depth_max - depth_min) * 255.0
    else:
        depth_normalized = np.zeros_like(depth)

    # Keep raw depth in 0-1 range for classification
# depth_normalized is still 0-255 for visualization only
    return depth.astype(np.float32), depth_normalized.astype(np.uint8)  

# ─────────────────────────────────────────
#  2D vs 3D CLASSIFICATION
# ─────────────────────────────────────────
def classify_2d_or_3d(depth_map, box, threshold=DEPTH_STD_THRESHOLD):
    """
    Core classification using depth std deviation.

    High std deviation = depth varies a lot = real 3D object
    Low std deviation  = depth is uniform  = flat 2D object
    """
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

    h, w = depth_map.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    depth_patch = depth_map[y1:y2, x1:x2]

    if depth_patch.size == 0:
        return "2D", 0.0, 0.0

    std_val = float(np.std(depth_patch))

    if std_val >= threshold:
        label = "3D"
        confidence = min(100.0, ((std_val - threshold) / threshold) * 100 + 60)
    else:
        label = "2D"
        confidence = min(100.0, ((threshold - std_val) / threshold) * 100 + 60)

    return label, std_val, confidence


# ─────────────────────────────────────────
#  MAIN PROCESSING FUNCTION
# ─────────────────────────────────────────
def process_image(rgb_path, yolo, depth_model, processor, device,
                  depth_path=None, threshold=DEPTH_STD_THRESHOLD):
    """
    Full pipeline for one image.
    Note: parameter names updated — depth_model and processor
    replace midas and transform from old pipeline.
    """
    img = cv2.imread(str(rgb_path))
    if img is None:
        print(f"  [Warning] Could not load image: {rgb_path}")
        return None, []

    h, w = img.shape[:2]

    # Step 1: YOLO Detection
    yolo_results = yolo(img, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
    boxes = yolo_results.boxes

    # Step 2: DepthAnything V2 Depth Estimation
    depth_raw, depth_vis = estimate_depth(img, depth_model, processor, device)
    depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

    output_img = img.copy()
    stats = []

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            coords    = box.xyxy[0].cpu().numpy()
            cls_id    = int(box.cls[0].cpu().numpy())
            conf      = float(box.conf[0].cpu().numpy())
            class_name = yolo.names[cls_id]

            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), \
                              int(coords[2]), int(coords[3])

            # Step 3: 2D/3D Classification
            label_3d, std_val, confidence = classify_2d_or_3d(
                depth_raw, coords, threshold)

            color = (0, 255, 0) if label_3d == "3D" else (0, 0, 255)

            cv2.rectangle(output_img, (x1, y1), (x2, y2), color, 2)

            text_top = f"{class_name} [{label_3d}]"
            text_bot = f"conf:{conf:.2f} std:{std_val:.1f}"

            (tw1, _), _ = cv2.getTextSize(text_top, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            (tw2, _), _ = cv2.getTextSize(text_bot, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            box_w = max(tw1, tw2) + 10
            label_y = y1 - 44 if y1 > 50 else y2 + 44

            cv2.rectangle(output_img, (x1, label_y),
                          (x1 + box_w, label_y + 44), color, -1)
            cv2.putText(output_img, text_top, (x1 + 4, label_y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(output_img, text_bot, (x1 + 4, label_y + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            cv2.rectangle(depth_colormap, (x1, y1), (x2, y2), color, 2)
            cv2.putText(depth_colormap, f"{label_3d}", (x1 + 3, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            stats.append({
                "class":          class_name,
                "dimension":      label_3d,
                "yolo_conf":      round(conf, 3),
                "depth_std":      round(std_val, 2),
                "dim_confidence": round(confidence, 1),
                "bbox":           [x1, y1, x2, y2]
            })

    # Side-by-side layout
    header_h  = 30
    rgb_header = np.zeros((header_h, w, 3), dtype=np.uint8)
    dep_header = np.zeros((header_h, w, 3), dtype=np.uint8)

    cv2.putText(rgb_header, "RGB + YOLOv8 Detection + 2D/3D Label",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(dep_header, "DepthAnything V2 Depth Estimation Map",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    left_panel  = np.vstack([rgb_header, output_img])
    right_panel = np.vstack([dep_header, depth_colormap])

    if depth_path is not None:
        gt_depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
        if gt_depth is not None:
            gt_norm  = cv2.normalize(gt_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            gt_color = cv2.applyColorMap(gt_norm, cv2.COLORMAP_JET)
            gt_color_resized = cv2.resize(gt_color, (w, h))
            gt_header = np.zeros((header_h, w, 3), dtype=np.uint8)
            cv2.putText(gt_header, "Ground Truth Depth",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            gt_panel = np.vstack([gt_header, gt_color_resized])
            result_image = np.hstack([left_panel, right_panel, gt_panel])
        else:
            result_image = np.hstack([left_panel, right_panel])
    else:
        result_image = np.hstack([left_panel, right_panel])

    return result_image, stats
