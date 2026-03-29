"""
SMART DEPTH VISION — Live Webcam Demo (Improved UI)
Clean high-contrast labels, better visibility, smoother experience.
Run: python live_demo.py
Controls:
    Q / ESC — Quit
    S       — Save current frame
    D       — Toggle depth map
    P       — Pause / Resume
    +/-     — Increase/decrease confidence threshold
"""

import cv2
import numpy as np
import torch
import time
from pathlib import Path
from pipeline_std import load_models, estimate_depth, classify_2d_or_3d

# ─────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────
WEBCAM_INDEX    = 0
DISPLAY_WIDTH   = 1280
CONFIDENCE      = 0.35
SHOW_DEPTH      = True
SAVE_PATH       = r"C:\Users\Ankush\Desktop\Btech\Capstone\results\webcam"
PROCESS_EVERY_N = 2

# ─────────────────────────────────────────
#  IMPROVED LABEL DRAWING
# ─────────────────────────────────────────
def draw_label(frame, x1, y1, x2, y2, class_name, label, conf, std_val, color):
    """
    Draw clean high-contrast bounding box and label.
    Always readable regardless of background color.
    """
    # Thick colored border for box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Corner accents — makes box look cleaner
    corner_len = min(20, (x2-x1)//4, (y2-y1)//4)
    thickness  = 3
    # Top-left
    cv2.line(frame, (x1, y1), (x1+corner_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1+corner_len), color, thickness)
    # Top-right
    cv2.line(frame, (x2, y1), (x2-corner_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1+corner_len), color, thickness)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1+corner_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2-corner_len), color, thickness)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2-corner_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2-corner_len), color, thickness)

    # Label content
    dim_text  = f"{label}"
    conf_text = f"{class_name}  {conf*100:.0f}%"
    std_text  = f"std: {std_val:.3f}"

    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.55
    thickness  = 1

    # Measure text sizes
    (dw, dh), _ = cv2.getTextSize(dim_text,  font, 0.7,  2)
    (cw, ch), _ = cv2.getTextSize(conf_text, font, font_scale, thickness)
    (sw, sh), _ = cv2.getTextSize(std_text,  font, 0.42, thickness)

    box_w = max(dw, cw, sw) + 20
    box_h = dh + ch + sh + 18

    # Position label — prefer above box, else below
    if y1 > box_h + 8:
        lx, ly = x1, y1 - box_h - 4
    else:
        lx, ly = x1, y2 + 4

    # Dark semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (lx, ly), (lx+box_w, ly+box_h),
                  (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    # Colored left accent bar
    cv2.rectangle(frame, (lx, ly), (lx+4, ly+box_h), color, -1)

    # Colored border around label
    cv2.rectangle(frame, (lx, ly), (lx+box_w, ly+box_h), color, 1)

    # Draw text
    ty = ly + dh + 4
    cv2.putText(frame, dim_text, (lx+10, ty),
                font, 0.7, color, 2)

    ty += ch + 4
    cv2.putText(frame, conf_text, (lx+10, ty),
                font, font_scale, (220, 220, 220), thickness)

    ty += sh + 4
    cv2.putText(frame, std_text, (lx+10, ty),
                font, 0.42, (150, 150, 150), thickness)


def draw_hud(frame, fps, conf_thresh, total_3d, total_2d,
             show_depth, paused, device):
    """Draw HUD overlay — FPS, counts, controls."""
    h, w = frame.shape[:2]

    # Top-left info panel
    panel_w, panel_h = 260, 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (0, 0), (panel_w, panel_h),
                  (60, 60, 60), 1)

    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(frame, "SMART DEPTH VISION", (10, 22),
                font, 0.5, (100, 180, 255), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}  |  {str(device).upper()}", (10, 44),
                font, 0.45, (180, 180, 180), 1)
    cv2.putText(frame, f"3D: {total_3d}   2D: {total_2d}", (10, 65),
                font, 0.5,
                (255, 255, 255), 1)

    # Color indicators
    cv2.rectangle(frame, (10, 74), (22, 86), (0, 255, 0), -1)
    cv2.putText(frame, "3D Object", (26, 85),
                font, 0.38, (200, 200, 200), 1)
    cv2.rectangle(frame, (110, 74), (122, 86), (0, 80, 255), -1)
    cv2.putText(frame, "2D Object", (126, 85),
                font, 0.38, (200, 200, 200), 1)

    cv2.putText(frame, f"Conf: {conf_thresh:.2f}  [+/-]", (10, 103),
                font, 0.38, (150, 150, 150), 1)

    # Controls bottom
    ctrl_y = h - 10
    cv2.putText(frame, "Q=Quit  S=Save  D=Depth  P=Pause  +/-=Conf",
                (10, ctrl_y), font, 0.38, (100, 100, 100), 1)

    # PAUSED banner
    if paused:
        pw, ph = 200, 40
        px, py = w//2 - pw//2, h//2 - ph//2
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (px, py), (px+pw, py+ph), (0,0,0), -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, "PAUSED", (px+30, py+28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 200, 255), 2)


def process_frame(frame, yolo, midas, transform, device, conf_thresh):
    """Run full pipeline on webcam frame."""
    depth_raw, depth_vis = estimate_depth(frame, midas, transform, device)
    depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

    results = yolo(frame, conf=conf_thresh, verbose=False)[0]
    boxes   = results.boxes

    annotated = frame.copy()
    count = {"3D": 0, "2D": 0}

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            coords     = box.xyxy[0].cpu().numpy()
            cls_id     = int(box.cls[0].cpu().numpy())
            conf       = float(box.conf[0].cpu().numpy())
            class_name = yolo.names[cls_id]

            x1, y1 = int(coords[0]), int(coords[1])
            x2, y2 = int(coords[2]), int(coords[3])

            # Try hybrid classification if available
            try:
                result = classify_2d_or_3d(depth_raw, coords)
                if len(result) == 4:
                    label, std_val, confidence, method = result
                else:
                    label, std_val, confidence = result
            except:
                label, std_val, confidence = classify_2d_or_3d(depth_raw, coords)

            color = (0, 220, 0) if label == "3D" else (0, 60, 255)
            count[label] += 1

            draw_label(annotated, x1, y1, x2, y2,
                      class_name, label, conf, std_val, color)

            # Depth map boxes
            cv2.rectangle(depth_colormap, (x1,y1),(x2,y2), color, 2)
            cv2.putText(depth_colormap, label, (x1+4, y1-6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, color, 1)

    return annotated, depth_colormap, count


def main():
    print("=" * 52)
    print("   SMART DEPTH VISION — Live Webcam Demo")
    print("=" * 52)
    print("\nControls:")
    print("  Q / ESC — Quit")
    print("  S       — Save frame")
    print("  D       — Toggle depth map")
    print("  P       — Pause / Resume")
    print("  + / -   — Adjust confidence\n")

    # Load models
    print("[Models] Loading...")
    result = load_models()

    # Handle both old (4 return) and new hybrid (5 return) pipeline
    if len(result) == 5:
        yolo, midas, transform, device, cnn_model = result
    else:
        yolo, midas, transform, device = result
        cnn_model = None

    # Open webcam
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam!")
        return

    print("[Live] Starting... Press Q to quit\n")

    save_dir = Path(SAVE_PATH)
    save_dir.mkdir(parents=True, exist_ok=True)

    show_depth  = SHOW_DEPTH
    paused      = False
    frame_count = 0
    save_count  = 0
    fps         = 0.0
    conf_thresh = CONFIDENCE
    last_result = None
    last_depth  = None
    last_count  = {"3D": 0, "2D": 0}
    t_prev      = time.time()

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            if frame_count % PROCESS_EVERY_N == 0:
                annotated, depth_colormap, count = process_frame(
                    frame, yolo, midas, transform, device, conf_thresh)
                last_result = annotated
                last_depth  = depth_colormap
                last_count  = count

                t_now  = time.time()
                fps    = PROCESS_EVERY_N / max(t_now - t_prev, 1e-6)
                t_prev = t_now
            else:
                if last_result is None:
                    continue
                annotated      = last_result
                depth_colormap = last_depth
                count          = last_count

        else:
            if last_result is None:
                continue
            annotated      = last_result
            depth_colormap = last_depth
            count          = last_count

        # Build display
        display = annotated.copy()
        draw_hud(display, fps, conf_thresh,
                 count["3D"], count["2D"],
                 show_depth, paused, device)

        if show_depth and last_depth is not None:
            dh, dw = display.shape[:2]
            depth_resized = cv2.resize(depth_colormap, (dw, dh))

            # Headers
            hdr_h = 25
            rgb_hdr = np.zeros((hdr_h, dw, 3), np.uint8)
            dep_hdr = np.zeros((hdr_h, dw, 3), np.uint8)
            cv2.putText(rgb_hdr, "Detection + 2D/3D Labels",
                        (8, 18), cv2.FONT_HERSHEY_DUPLEX, 0.45, (180,180,180), 1)
            cv2.putText(dep_hdr, "MiDaS Depth Map",
                        (8, 18), cv2.FONT_HERSHEY_DUPLEX, 0.45, (180,180,180), 1)

            left  = np.vstack([rgb_hdr, display])
            right = np.vstack([dep_hdr, depth_resized])
            combined = np.hstack([left, right])
        else:
            combined = display

        # Resize for display
        h_c, w_c = combined.shape[:2]
        scale    = DISPLAY_WIDTH / w_c
        combined_display = cv2.resize(
            combined, (DISPLAY_WIDTH, int(h_c * scale)))

        cv2.imshow("Smart Depth Vision  [Q=Quit  S=Save  D=Depth  P=Pause]",
                   combined_display)

        key = cv2.waitKey(1) & 0xFF

        if key in [ord('q'), ord('Q'), 27]:
            break
        elif key == ord('s'):
            save_count += 1
            fname = save_dir / f"capture_{save_count:04d}.jpg"
            cv2.imwrite(str(fname), combined)
            print(f"  [Saved] {fname}")
        elif key == ord('d'):
            show_depth = not show_depth
        elif key == ord('p'):
            paused = not paused
        elif key in [ord('+'), ord('=')]:
            conf_thresh = min(0.9, conf_thresh + 0.05)
            print(f"  [Conf] {conf_thresh:.2f}")
        elif key in [ord('-'), ord('_')]:
            conf_thresh = max(0.1, conf_thresh - 0.05)
            print(f"  [Conf] {conf_thresh:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Done] Frames: {frame_count} | Saved: {save_count}")


if __name__ == "__main__":
    main()
