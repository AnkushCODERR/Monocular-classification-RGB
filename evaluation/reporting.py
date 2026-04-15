from __future__ import annotations

import csv
import json
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    metrics = summary["metrics"]
    confusion = summary["confusion_matrix"]
    per_class = summary["per_class_accuracy"]

    lines = [
        "# Smart Depth Vision Evaluation Report",
        "",
        "## Summary",
        "",
        f"- Evaluated samples: {summary['total_evaluated']}",
        f"- Skipped samples: {summary['skipped']}",
        f"- Depth backend: {summary['depth_backend']}",
        f"- Detector weights: {summary['yolo_weights']}",
        "",
        "## Core Metrics",
        "",
        f"- Accuracy: {metrics['accuracy']}%",
        f"- Precision: {metrics['precision']}%",
        f"- Recall: {metrics['recall']}%",
        f"- F1 Score: {metrics['f1_score']}%",
        "",
        "## Confusion Matrix",
        "",
        "| Ground Truth | Predicted 3D | Predicted 2D |",
        "|---|---:|---:|",
        f"| True 3D | {confusion['TP']} | {confusion['FN']} |",
        f"| True 2D | {confusion['FP']} | {confusion['TN']} |",
        "",
        "## Per-Class Accuracy",
        "",
        "| Class | Accuracy (%) | Correct | Total |",
        "|---|---:|---:|---:|",
    ]

    for row in per_class:
        lines.append(
            f"| {row['class_name']} | {row['accuracy']} | {row['correct']} | {row['total']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Use this report section directly in the capstone report under Results and Analysis.",
            "Recommended discussion points:",
            "",
            "- Which types of 2D objects are easiest or hardest for the system.",
            "- How the selected depth backend affects results.",
            "- Where YOLO detection errors propagate into final reasoning.",
            "- Why screen-context logic improves real-world behavior.",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")
