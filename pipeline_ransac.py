"""
SMART DEPTH VISION
Real-Time Monocular Spatial Awareness Using YOLOv8 and Deep Depth Estimation
Core Pipeline: Object Detection + Depth Estimation + 2D/3D Classification
Classifier: RANSAC Plane Fitting (upgraded from std deviation)
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from PIL import Image
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────
CONFIDENCE_THRESHOLD  = 0.35   # YOLO detection confidence
RANSAC_ITERATIONS     = 50     # how many random planes to try
RANSAC_THRESHOLD      = 10.0   # how close a point must be to plane to count as inlier
INLIER_RATIO_2D       = 0.87   # if inlier ratio >= this → 2D (flat surface)
MIN_POINTS            = 10     # minimum depth points needed to run RANSAC


# ─────────────────────────────────────────
#  LOAD MODELS (called once at startup)
# ─────────────────────────────────────────
def load_models():
    """Load YOLOv8 and MiDaS models onto GPU if available."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [Device] Using: {device}")

    # YOLOv8 - object detection
    print("  [YOLOv8] Loading model...")
    yolo = YOLO("yolov8m.pt")

    # MiDaS - depth estimation
    print("  [MiDaS] Loading model...")
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    midas.to(device)
    midas.eval()

    # MiDaS transform
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = midas_transforms.small_transform

    print("  [Models] Both models loaded successfully!\n")
    return yolo, midas, transform, device


# ─────────────────────────────────────────
#  DEPTH ESTIMATION
# ─────────────────────────────────────────
def estimate_depth(rgb_image, midas, transform, device):
    """
    Given an RGB image (numpy array BGR), return a normalized depth map.
    Returns depth map as numpy float32 array (same HxW as input).
    """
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

    depth_min, depth_max = depth.min(), depth.max()
    if depth_max - depth_min > 0:
        depth_normalized = (depth - depth_min) / (depth_max - depth_min) * 255.0
    else:
        depth_normalized = np.zeros_like(depth)

    return depth.astype(np.float32), depth_normalized.astype(np.uint8)


# ─────────────────────────────────────────
#  RANSAC PLANE FITTING
# ─────────────────────────────────────────
def ransac_plane_fit(depth_patch,
                     iterations=RANSAC_ITERATIONS,
                     threshold=RANSAC_THRESHOLD,
                     min_points=MIN_POINTS):
    """
    Fit a plane to depth values using RANSAC.

    A flat/2D surface has depth values that all lie on one plane.
    A 3D object has depth values scattered in 3D space — no single plane fits well.

    Logic:
    1. Convert depth patch into 3D points (x, y, depth)
    2. Randomly sample 3 points → fit a plane
    3. Count how many OTHER points are close to this plane (inliers)
    4. Repeat N times → keep best plane
    5. Return inlier ratio (high = flat = 2D, low = not flat = 3D)

    Args:
        depth_patch: 2D numpy array of depth values
        iterations: number of RANSAC iterations
        threshold: max distance from plane to count as inlier
        min_points: minimum points needed

    Returns:
        inlier_ratio: float 0.0 to 1.0
        best_inliers: count of best inliers found
    """
    h, w = depth_patch.shape

    # Build 3D point cloud from depth patch
    # Each point = (x_pixel, y_pixel, depth_value)
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    points = np.stack([
        xs.flatten().astype(np.float32),
        ys.flatten().astype(np.float32),
        depth_patch.flatten()
    ], axis=1)  # shape: (N, 3)

    # Remove NaN or inf values
    valid = np.isfinite(points[:, 2])
    points = points[valid]
    n = len(points)

    if n < min_points:
        # Not enough points — fall back to std deviation check
        std_val = float(np.std(depth_patch))
        # Treat as 2D if std is very low
        return 1.0 if std_val < 8.0 else 0.0, 0

    best_inliers = 0

    for _ in range(iterations):
        # Step 1: randomly pick 3 points
        idx = np.random.choice(n, 3, replace=False)
        p1, p2, p3 = points[idx[0]], points[idx[1]], points[idx[2]]

        # Step 2: fit plane through these 3 points
        # Plane equation: ax + by + cz + d = 0
        # Normal vector = (p2-p1) cross (p3-p1)
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)

        # Skip degenerate planes (collinear points)
        norm_magnitude = np.linalg.norm(normal)
        if norm_magnitude < 1e-6:
            continue

        normal = normal / norm_magnitude
        d = -np.dot(normal, p1)

        # Step 3: count inliers
        # Distance from each point to plane = |ax + by + cz + d|
        distances = np.abs(points @ normal + d)
        inliers = int(np.sum(distances < threshold))

        if inliers > best_inliers:
            best_inliers = inliers

    inlier_ratio = best_inliers / n
    return inlier_ratio, best_inliers


# ─────────────────────────────────────────
#  2D vs 3D CLASSIFICATION — RANSAC
# ─────────────────────────────────────────
def classify_2d_or_3d(depth_map, box,
                       threshold=INLIER_RATIO_2D,
                       ransac_thresh=RANSAC_THRESHOLD,
                       iterations=RANSAC_ITERATIONS):
    """
    RANSAC-based 2D/3D classification.

    Replaces simple std deviation with plane fitting:
    - High inlier ratio → object fits a flat plane → 2D
    - Low inlier ratio  → object does not fit a plane → 3D

    This handles noisy depth readings much better than std deviation
    because RANSAC ignores outliers automatically.

    Args:
        depth_map: full image depth map (float32)
        box: bounding box [x1, y1, x2, y2]
        threshold: inlier ratio threshold for 2D classification
        ransac_thresh: max distance to count point as inlier
        iterations: RANSAC iterations

    Returns:
        label: "3D" or "2D"
        inlier_ratio: the actual inlier ratio (replaces std_val)
        confidence: how confident we are (0-100%)
    """
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

    # Clamp to image bounds
    h, w = depth_map.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    # Extract depth patch within bounding box
    depth_patch = depth_map[y1:y2, x1:x2]

    if depth_patch.size == 0:
        return "2D", 0.0, 0.0

    # Run RANSAC plane fitting
    inlier_ratio, best_inliers = ransac_plane_fit(
        depth_patch,
        iterations=iterations,
        threshold=ransac_thresh
    )

    # Classification based on inlier ratio
    if inlier_ratio >= threshold:
        label = "2D"
        confidence = min(100.0, ((inlier_ratio - threshold) / (1.0 - threshold)) * 100 + 60)
    else:
        label = "3D"
        confidence = min(100.0, ((threshold - inlier_ratio) / threshold) * 100 + 60)

    return label, inlier_ratio, confidence


# ─────────────────────────────────────────
#  MAIN PROCESSING FUNCTION
# ─────────────────────────────────────────
def process_image(rgb_path, yolo, midas, transform, device,
                  depth_path=None, threshold=INLIER_RATIO_2D):
    """
    Full pipeline for one image:
    1. Load RGB image
    2. Run YOLOv8 detection
    3. Run MiDaS depth estimation
    4. Classify each detected object as 2D or 3D using RANSAC
    5. Return annotated result image + stats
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
            coords = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            class_name = yolo.names[cls_id]

            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), \
                              int(coords[2]), int(coords[3])

            # Step 3: RANSAC 2D/3D Classification
            label_3d, inlier_ratio, confidence = classify_2d_or_3d(
                depth_raw, coords, threshold
            )

            color = (0, 255, 0) if label_3d == "3D" else (0, 0, 255)

            cv2.rectangle(output_img, (x1, y1), (x2, y2), color, 2)

            # Label — show inlier ratio instead of std
            text_top = f"{class_name} [{label_3d}]"
            text_bot = f"conf:{conf:.2f} inlier:{inlier_ratio:.2f}"

            (tw1, th1), _ = cv2.getTextSize(text_top, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            (tw2, th2), _ = cv2.getTextSize(text_bot, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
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
                "inlier_ratio":   round(inlier_ratio, 3),
                "dim_confidence": round(confidence, 1),
                "bbox":           [x1, y1, x2, y2]
            })

    # Side-by-side layout
    header_h = 30
    rgb_header = np.zeros((header_h, w, 3), dtype=np.uint8)
    dep_header = np.zeros((header_h, w, 3), dtype=np.uint8)

    cv2.putText(rgb_header, "RGB + YOLOv8 Detection + 2D/3D Label (RANSAC)",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(dep_header, "MiDaS Depth Estimation Map",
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
