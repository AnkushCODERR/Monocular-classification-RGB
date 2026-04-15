from __future__ import annotations

import cv2
import numpy as np


def draw_panel_title(image: np.ndarray, title: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), (18, 18, 18), -1)
    cv2.putText(image, title, (12, 21), cv2.FONT_HERSHEY_DUPLEX, 0.55, (230, 230, 230), 1)


def draw_detection(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    title: str,
    subtitle_top: str,
    subtitle_bottom: str,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label_h = 68
    label_w = max(320, int(max(len(title), len(subtitle_top), len(subtitle_bottom)) * 10))
    ly = y1 - label_h - 6 if y1 > label_h + 10 else y2 + 6

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, ly), (x1 + label_w, ly + label_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(frame, (x1, ly), (x1 + 4, ly + label_h), color, -1)
    cv2.rectangle(frame, (x1, ly), (x1 + label_w, ly + label_h), color, 1)

    cv2.putText(frame, title, (x1 + 12, ly + 20), cv2.FONT_HERSHEY_DUPLEX, 0.62, color, 2)
    cv2.putText(frame, subtitle_top, (x1 + 12, ly + 42), cv2.FONT_HERSHEY_DUPLEX, 0.5, (240, 240, 240), 1)
    cv2.putText(frame, subtitle_bottom, (x1 + 12, ly + 60), cv2.FONT_HERSHEY_DUPLEX, 0.48, (210, 210, 210), 1)


def draw_hud(frame: np.ndarray, fps: float, device_label: str, total_detections: int) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (300, 72), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.rectangle(frame, (0, 0), (300, 72), (55, 55, 55), 1)

    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(frame, "SMART DEPTH VISION", (10, 22), font, 0.5, (90, 180, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 44), font, 0.45, (235, 235, 235), 1)
    cv2.putText(frame, f"Device: {device_label}  Objects: {total_detections}", (90, 44), font, 0.4, (180, 180, 180), 1)
    cv2.putText(frame, "Q Quit   D Toggle Depth   S Save", (10, 63), font, 0.38, (150, 150, 150), 1)
