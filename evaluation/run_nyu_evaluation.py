from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from evaluation.reporting import write_csv, write_json, write_markdown_report
from smart_depth_vision.config import LiveDemoConfig
from smart_depth_vision.pipeline import SmartDepthPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = PROJECT_ROOT / "extracted" / "images"
DEFAULT_LABELS = PROJECT_ROOT / "extracted" / "labels"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "evaluation"

NYU40_CLASSES = {
    0: "unlabeled",
    1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair", 6: "sofa", 7: "table",
    8: "door", 9: "window", 10: "bookshelf", 11: "picture", 12: "counter", 13: "blinds",
    14: "desk", 15: "shelves", 16: "curtain", 17: "dresser", 18: "pillow", 19: "mirror",
    20: "floor_mat", 21: "clothes", 22: "ceiling", 23: "books", 24: "refrigerator",
    25: "television", 26: "paper", 27: "towel", 28: "shower_curtain", 29: "box",
    30: "whiteboard", 31: "person", 32: "night_stand", 33: "toilet", 34: "sink",
    35: "lamp", 36: "bathtub", 37: "bag", 38: "otherstructure", 39: "otherfurniture", 40: "otherprop",
}

FLAT_2D_CLASS_IDS = {11, 19, 25, 26, 30}
SKIP_CLASS_IDS = {0, 1, 2, 22}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Smart Depth Vision evaluation on NYU labels.")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-images", type=int, default=300)
    parser.add_argument("--yolo-weights", type=str, default="yolov8n.pt")
    parser.add_argument("--detection-confidence", type=float, default=0.35)
    return parser.parse_args()


def get_ground_truth_from_label(label_img: np.ndarray):
    if label_img.dtype != np.uint16:
        label_img = label_img.astype(np.uint16)

    unique, counts = np.unique(label_img, return_counts=True)
    valid_mask = ~np.isin(unique, list(SKIP_CLASS_IDS))
    unique = unique[valid_mask]
    counts = counts[valid_mask]

    if len(unique) == 0:
        return None, "unlabeled", 0

    dominant_idx = int(np.argmax(counts))
    class_id = int(unique[dominant_idx])
    class_name = NYU40_CLASSES.get(class_id, f"class_{class_id}")
    gt_label = "2D" if class_id in FLAT_2D_CLASS_IDS else "3D"
    return gt_label, class_name, class_id


def compute_metrics(tp: int, tn: int, fp: int, fn: int) -> dict:
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total * 100 if total else 0.0
    precision = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    recall = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": round(accuracy, 2),
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1_score": round(f1, 2),
    }


def build_pipeline(args: argparse.Namespace) -> SmartDepthPipeline:
    config = LiveDemoConfig()
    config.models.yolo_weights = args.yolo_weights
    config.models.enable_clip = False
    config.thresholds.detection_confidence = args.detection_confidence
    return SmartDepthPipeline(config, PROJECT_ROOT)


def predict_image_label(pipeline: SmartDepthPipeline, image_bgr: np.ndarray) -> tuple[str, dict]:
    result = pipeline.process_frame(image_bgr, show_depth=False)
    if result.detections:
        votes = Counter(item["dimension"] for item in result.detections)
        predicted_label = "3D" if votes.get("3D", 0) >= votes.get("2D", 0) else "2D"
        mean_dim_conf = float(np.mean([item["dimension_confidence"] for item in result.detections]))
        return predicted_label, {
            "num_detections": len(result.detections),
            "mean_dimension_confidence": round(mean_dim_conf, 2),
            "vote_3d": votes.get("3D", 0),
            "vote_2d": votes.get("2D", 0),
        }

    depth_map, _ = pipeline.estimate_depth(image_bgr)
    h, w = image_bgr.shape[:2]
    margin_x = int(w * 0.2)
    margin_y = int(h * 0.2)
    decision = pipeline.reasoner.classify_dimension(
        image_bgr,
        depth_map,
        (margin_x, margin_y, w - margin_x, h - margin_y),
    )
    return decision.label, {
        "num_detections": 0,
        "mean_dimension_confidence": round(decision.confidence * 100.0, 2),
        "vote_3d": 1 if decision.label == "3D" else 0,
        "vote_2d": 1 if decision.label == "2D" else 0,
    }


def main() -> None:
    args = parse_args()

    if not args.images.exists():
        raise FileNotFoundError(f"Images folder not found: {args.images}")
    if not args.labels.exists():
        raise FileNotFoundError(f"Labels folder not found: {args.labels}")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Evaluation] Loading Smart Depth Vision pipeline...")
    pipeline = build_pipeline(args)

    image_files = sorted(args.images.glob("*.png"))[: args.max_images]
    print(f"[Evaluation] Found {len(image_files)} images")

    tp = tn = fp = fn = 0
    skipped = 0
    detailed_rows: list[dict] = []
    class_correct: dict[str, int] = {}
    class_total: dict[str, int] = {}

    for image_path in tqdm(image_files, desc="Evaluating", ncols=80):
        label_path = args.labels / image_path.name
        if not label_path.exists():
            skipped += 1
            continue

        image_bgr = cv2.imread(str(image_path))
        label_img = cv2.imread(str(label_path), cv2.IMREAD_ANYDEPTH)
        if image_bgr is None or label_img is None:
            skipped += 1
            continue

        gt_label, class_name, class_id = get_ground_truth_from_label(label_img)
        if gt_label is None:
            skipped += 1
            continue

        pred_label, metadata = predict_image_label(pipeline, image_bgr)
        correct = pred_label == gt_label

        if gt_label == "3D" and pred_label == "3D":
            tp += 1
        elif gt_label == "2D" and pred_label == "2D":
            tn += 1
        elif gt_label == "3D" and pred_label == "2D":
            fn += 1
        else:
            fp += 1

        class_total[class_name] = class_total.get(class_name, 0) + 1
        class_correct[class_name] = class_correct.get(class_name, 0) + (1 if correct else 0)

        detailed_rows.append(
            {
                "image": image_path.stem,
                "class_name": class_name,
                "class_id": class_id,
                "gt_label": gt_label,
                "pred_label": pred_label,
                "correct": correct,
                **metadata,
            }
        )

    metrics = compute_metrics(tp, tn, fp, fn)
    total_evaluated = tp + tn + fp + fn

    per_class_accuracy = []
    for class_name, total in sorted(class_total.items(), key=lambda item: (-item[1], item[0])):
        correct = class_correct[class_name]
        per_class_accuracy.append(
            {
                "class_name": class_name,
                "accuracy": round(correct / total * 100, 2),
                "correct": correct,
                "total": total,
            }
        )

    summary = {
        "total_evaluated": total_evaluated,
        "skipped": skipped,
        "depth_backend": pipeline.models.depth_backend,
        "yolo_weights": args.yolo_weights,
        "detection_confidence": args.detection_confidence,
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "metrics": metrics,
        "per_class_accuracy": per_class_accuracy,
    }

    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "detailed_results.json", {"rows": detailed_rows})
    write_csv(out_dir / "detailed_results.csv", detailed_rows)
    write_markdown_report(out_dir / "evaluation_report.md", summary)

    latest_dir = out_dir / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    write_json(latest_dir / "summary.json", summary)
    write_json(latest_dir / "detailed_results.json", {"rows": detailed_rows})
    write_csv(latest_dir / "detailed_results.csv", detailed_rows)
    write_markdown_report(latest_dir / "evaluation_report.md", summary)

    print("[Evaluation] Done")
    print(f"  Evaluated: {total_evaluated}")
    print(f"  Skipped: {skipped}")
    print(f"  Accuracy: {metrics['accuracy']}%")
    print(f"  Precision: {metrics['precision']}%")
    print(f"  Recall: {metrics['recall']}%")
    print(f"  F1 Score: {metrics['f1_score']}%")
    print(f"  Saved results to: {out_dir}")


if __name__ == "__main__":
    main()
