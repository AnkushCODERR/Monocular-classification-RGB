"""
SMART DEPTH VISION — Accuracy Evaluation v2 (YOLOv8 Boxes) on NYU Dataset
---------------------------------------------------------
Evaluates our 2D/3D classifier against NYU ground truth labels.

Logic:
- NYU label classes like picture, mirror, television, paper, whiteboard = 2D
- Everything else (chair, table, bed, sofa etc) = 3D
- We run our pipeline on each image and compare with ground truth

Run: python evaluate_accuracy.py
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import json
from pipeline_std import load_models, estimate_depth, classify_2d_or_3d

# ─────────────────────────────────────────────────────────
#  PATHS — update if needed
# ─────────────────────────────────────────────────────────
NYU_IMAGES  = r"C:\Users\Ankush\Desktop\Btech\Capstone\Capstone_project\extracted\images"
NYU_DEPTHS  = r"C:\Users\Ankush\Desktop\Btech\Capstone\Capstone_project\extracted\depths"
NYU_LABELS  = r"C:\Users\Ankush\Desktop\Btech\Capstone\Capstone_project\extracted\labels"
RESULTS_OUT = r"C:\Users\Ankush\Desktop\Btech\Capstone\results\accuracy"

# How many images to evaluate (keep low first, increase later)
MAX_IMAGES = 1449

# ─────────────────────────────────────────────────────────
#  NYU CLASS DEFINITIONS
# ─────────────────────────────────────────────────────────

# NYU40 standard class names (index = class ID)
NYU40_CLASSES = {
    0: "unlabeled",
    1: "wall",        2: "floor",       3: "cabinet",     4: "bed",
    5: "chair",       6: "sofa",        7: "table",       8: "door",
    9: "window",     10: "bookshelf",  11: "picture",    12: "counter",
    13: "blinds",    14: "desk",       15: "shelves",    16: "curtain",
    17: "dresser",   18: "pillow",     19: "mirror",     20: "floor_mat",
    21: "clothes",   22: "ceiling",    23: "books",      24: "refridgerator",
    25: "television",26: "paper",      27: "towel",      28: "shower_curtain",
    29: "box",       30: "whiteboard", 31: "person",     32: "night_stand",
    33: "toilet",    34: "sink",       35: "lamp",       36: "bathtub",
    37: "bag",       38: "otherstructure", 39: "otherfurniture", 40: "otherprop"
}

# Classes that are FLAT / 2D representations
FLAT_2D_CLASS_IDS = {
    11,  # picture
    19,  # mirror
    25,  # television
    26,  # paper
    30,  # whiteboard
}

# Classes to SKIP (background, structure — not meaningful objects)
SKIP_CLASS_IDS = {
    0,   # unlabeled
    1,   # wall
    2,   # floor
    22,  # ceiling
}


def get_ground_truth_from_label(label_img):
    """
    Given a NYU label image (16-bit PNG),
    determine the dominant object class and whether it's 2D or 3D.

    Returns:
        gt_label: "2D" or "3D"
        dominant_class: class name string
        class_id: integer class ID
    """
    # Read as 16-bit
    if label_img.dtype != np.uint16:
        label_img = label_img.astype(np.uint16)

    # Find all unique class IDs (excluding background/skip classes)
    unique, counts = np.unique(label_img, return_counts=True)

    # Filter out skip classes
    valid_mask = ~np.isin(unique, list(SKIP_CLASS_IDS))
    unique = unique[valid_mask]
    counts = counts[valid_mask]

    if len(unique) == 0:
        return None, "unlabeled", 0

    # Dominant class = most pixels
    dominant_idx = np.argmax(counts)
    dominant_class_id = int(unique[dominant_idx])
    dominant_class_name = NYU40_CLASSES.get(dominant_class_id, f"class_{dominant_class_id}")

    # Ground truth label
    gt_label = "2D" if dominant_class_id in FLAT_2D_CLASS_IDS else "3D"

    return gt_label, dominant_class_name, dominant_class_id


def predict_2d_or_3d(img_bgr, depth_raw, yolo, confidence_thresh=0.35):
    """
    Our pipeline prediction using YOLOv8 bounding boxes.
    Majority vote across all detected boxes. Falls back to center region if no detections.
    """
    h, w = img_bgr.shape[:2]
    results = yolo(img_bgr, conf=confidence_thresh, verbose=False)[0]
    boxes = results.boxes
    if boxes is not None and len(boxes) > 0:
        labels = []
        stds = []
        for box in boxes:
            coords = box.xyxy[0].cpu().numpy()
            label, std_val, conf = classify_2d_or_3d(depth_raw, coords)
            labels.append(label)
            stds.append(std_val)
        count_3d = labels.count("3D")
        count_2d = labels.count("2D")
        final_label = "3D" if count_3d >= count_2d else "2D"
        return final_label, float(np.mean(stds)), 0.0
    else:
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        box = np.array([margin_x, margin_y, w - margin_x, h - margin_y])
        label, std_val, confidence = classify_2d_or_3d(depth_raw, box)
        return label, std_val, confidence


def compute_metrics(tp, tn, fp, fn):
    """Compute accuracy, precision, recall, F1."""
    total = tp + tn + fp + fn
    accuracy  = (tp + tn) / total * 100 if total > 0 else 0
    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return accuracy, precision, recall, f1


def main():
    print("=" * 58)
    print("   SMART DEPTH VISION — Accuracy Evaluation v2 (YOLOv8 Boxes)")
    print("=" * 58)

    # ── Validate paths ─────────────────────────────────────
    for path, name in [(NYU_IMAGES, "images"), (NYU_DEPTHS, "depths"), (NYU_LABELS, "labels")]:
        if not Path(path).exists():
            print(f"[ERROR] {name} folder not found: {path}")
            return

    # ── Output folder ──────────────────────────────────────
    out_dir = Path(RESULTS_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load models ────────────────────────────────────────
    print("\n[Models] Loading YOLOv8 + MiDaS...")
    yolo, midas, transform, device = load_models()

    # ── Get image list ─────────────────────────────────────
    img_dir   = Path(NYU_IMAGES)
    img_files = sorted(img_dir.glob("*.png"))[:MAX_IMAGES]
    print(f"\n[Dataset] Evaluating {len(img_files)} images from NYU dataset")

    # ── Evaluation counters ────────────────────────────────
    # For 3D = Positive, 2D = Negative
    tp = tn = fp = fn = 0
    skipped = 0
    results_log = []

    # Per class tracking
    class_correct = {}
    class_total   = {}

    print("\n[Running] Evaluating pipeline...\n")

    for img_path in tqdm(img_files, desc="Evaluating", ncols=70):
        stem = img_path.stem  # e.g. "00000"

        # Load image
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            skipped += 1
            continue

        # Load label (16-bit)
        label_path = Path(NYU_LABELS) / f"{stem}.png"
        if not label_path.exists():
            skipped += 1
            continue

        label_img = cv2.imread(str(label_path), cv2.IMREAD_ANYDEPTH)
        if label_img is None:
            skipped += 1
            continue

        # Get ground truth
        gt_label, class_name, class_id = get_ground_truth_from_label(label_img)
        if gt_label is None:
            skipped += 1
            continue

        # Run our pipeline
        depth_raw, _ = estimate_depth(img_bgr, midas, transform, device)
        pred_label, std_val, confidence = predict_2d_or_3d(img_bgr, depth_raw, yolo)

        # Compare
        correct = (pred_label == gt_label)

        # Update confusion matrix
        if gt_label == "3D" and pred_label == "3D": tp += 1
        elif gt_label == "2D" and pred_label == "2D": tn += 1
        elif gt_label == "3D" and pred_label == "2D": fn += 1
        elif gt_label == "2D" and pred_label == "3D": fp += 1

        # Per class tracking
        if class_name not in class_total:
            class_total[class_name]   = 0
            class_correct[class_name] = 0
        class_total[class_name]   += 1
        class_correct[class_name] += 1 if correct else 0

        results_log.append({
            "image":       stem,
            "class":       class_name,
            "gt_label":    gt_label,
            "pred_label":  pred_label,
            "depth_std":   round(float(std_val), 2),
            "correct":     correct
        })

    # ── Compute metrics ────────────────────────────────────
    accuracy, precision, recall, f1 = compute_metrics(tp, tn, fp, fn)
    total_evaluated = tp + tn + fp + fn

    # ── Print results ──────────────────────────────────────
    print("\n" + "=" * 58)
    print("           EVALUATION RESULTS")
    print("=" * 58)
    print(f"  Images evaluated  : {total_evaluated}")
    print(f"  Images skipped    : {skipped}")
    print(f"\n  CONFUSION MATRIX:")
    print(f"  ┌─────────────────────────────────┐")
    print(f"  │              Predicted           │")
    print(f"  │          3D        2D            │")
    print(f"  │ True 3D  TP={tp:<5}   FN={fn:<5}       │")
    print(f"  │ True 2D  FP={fp:<5}   TN={tn:<5}       │")
    print(f"  └─────────────────────────────────┘")
    print(f"\n  METRICS:")
    print(f"  Accuracy   : {accuracy:.2f}%")
    print(f"  Precision  : {precision:.2f}%")
    print(f"  Recall     : {recall:.2f}%")
    print(f"  F1 Score   : {f1:.2f}%")

    print(f"\n  PER CLASS ACCURACY:")
    for cls in sorted(class_total.keys(), key=lambda x: -class_total[x]):
        acc = class_correct[cls] / class_total[cls] * 100
        total = class_total[cls]
        bar = "█" * int(acc / 5)
        print(f"  {cls:<20} {acc:5.1f}%  ({class_correct[cls]}/{total})  {bar}")

    print("=" * 58)

    # ── Save results ───────────────────────────────────────
    summary = {
        "total_evaluated": total_evaluated,
        "skipped": skipped,
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "metrics": {
            "accuracy":  round(accuracy, 2),
            "precision": round(precision, 2),
            "recall":    round(recall, 2),
            "f1_score":  round(f1, 2)
        },
        "per_class_accuracy": {
            cls: round(class_correct[cls] / class_total[cls] * 100, 2)
            for cls in class_total
        },
        "detailed_results": results_log
    }

    out_json = out_dir / "accuracy_results_v2.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Saved] Full results → {out_json}")
    print("\n  These numbers go directly into your project report!")
    print("  Section: Results & Analysis → Table 1: Classification Performance")


if __name__ == "__main__":
    main()
