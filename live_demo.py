"""
SMART DEPTH VISION — Live Webcam Demo
Real-Time 2D/3D Object Classification using Webcam
Run: python live_demo.py
Controls:
    Q — Quit
    S — Save current frame to results/webcam/
    D — Toggle depth map display
    P — Pause / Resume
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import time
from pathlib import Path
from pipeline import load_models, estimate_depth, classify_2d_or_3d

# ─────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────
WEBCAM_INDEX      = 0       # 0 = default webcam, try 1 if not working
DISPLAY_WIDTH     = 1280    # output window width
CONFIDENCE        = 0.35    # YOLO confidence threshold
SHOW_DEPTH        = True    # show depth map side by side
SAVE_PATH         = r"C:\Users\Ankush\Desktop\Btech\Capstone\results\webcam"
PROCESS_EVERY_N   = 2       # process every Nth frame (1=every frame, 2=every other)


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def draw_legend(frame):
    """Draw 2D/3D legend on frame."""
    h, w = frame.shape[:2]
    # Green = 3D
    cv2.rectangle(frame, (w-160, h-60), (w-10, h-10), (0,0,0), -1)
    cv2.rectangle(frame, (w-155, h-55), (w-100, h-35), (0,255,0), -1)
    cv2.putText(frame, "3D Object", (w-95, h-38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    cv2.rectangle(frame, (w-155, h-30), (w-100, h-15), (0,0,255), -1)
    cv2.putText(frame, "2D Object", (w-95, h-18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)


def process_frame(frame, yolo, midas, transform, device):
    """
    Run full pipeline on a single webcam frame.
    Returns annotated frame and depth colormap.
    """
    # ── YOLOv8 Detection ──────────────────
    results = yolo(frame, conf=CONFIDENCE, verbose=False)[0]
    boxes = results.boxes

    # ── MiDaS Depth Estimation ────────────
    depth_raw, depth_vis = estimate_depth(frame, midas, transform, device)
    depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

    annotated = frame.copy()
    detection_count = {"2D": 0, "3D": 0}

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            coords = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].cpu().numpy())
            conf   = float(box.conf[0].cpu().numpy())
            name   = yolo.names[cls_id]

            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), \
                              int(coords[2]), int(coords[3])

            # 2D/3D classification
            label, std_val, confidence = classify_2d_or_3d(depth_raw, coords)
            color = (0, 255, 0) if label == "3D" else (0, 0, 255)
            detection_count[label] += 1

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label background
            txt = f"{name} [{label}]"
            txt2 = f"{conf:.2f} | std:{std_val:.0f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            box_w = max(tw, 130) + 8

            label_y = y1 - 42 if y1 > 48 else y2 + 42
            cv2.rectangle(annotated, (x1, label_y - 2),
                          (x1 + box_w, label_y + 40), color, -1)
            cv2.putText(annotated, txt,  (x1+4, label_y+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv2.putText(annotated, txt2, (x1+4, label_y+32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,(255,255,255), 1)

            # Also mark on depth map
            cv2.rectangle(depth_colormap, (x1,y1),(x2,y2), color, 2)
            cv2.putText(depth_colormap, label, (x1+3, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Detection counter top-right
    h, w = annotated.shape[:2]
    cv2.rectangle(annotated, (w-180, 0), (w, 65), (0,0,0), -1)
    cv2.putText(annotated, f"3D: {detection_count['3D']}",
                (w-170, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(annotated, f"2D: {detection_count['2D']}",
                (w-170, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,100,255), 2)

    draw_legend(annotated)

    return annotated, depth_colormap


def main():
    print("=" * 52)
    print("    SMART DEPTH VISION — Live Webcam Demo")
    print("=" * 52)
    print("\nControls:")
    print("  Q — Quit")
    print("  S — Save current frame")
    print("  D — Toggle depth map")
    print("  P — Pause / Resume\n")

    # ── Load models ───────────────────────────────────
    print("[Models] Loading YOLOv8 + MiDaS...")
    yolo, midas, transform, device = load_models()

    # ── Open webcam ───────────────────────────────────
    print(f"[Webcam] Opening camera {WEBCAM_INDEX}...")
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam!")
        return

    print("[Webcam] Camera opened successfully!")
    print("[Live]   Starting real-time detection...\n")

    # ── Save folder ───────────────────────────────────
    save_dir = Path(SAVE_PATH)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── State variables ───────────────────────────────
    show_depth  = SHOW_DEPTH
    paused      = False
    frame_count = 0
    save_count  = 0
    fps         = 0.0
    last_result = None
    last_depth  = None
    t_prev      = time.time()

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from webcam!")
                break

            frame_count += 1

            # Process every Nth frame for speed
            if frame_count % PROCESS_EVERY_N == 0:
                annotated, depth_colormap = process_frame(
                    frame, yolo, midas, transform, device)
                last_result = annotated
                last_depth  = depth_colormap

                # FPS calculation
                t_now = time.time()
                fps = 1.0 / max(t_now - t_prev, 1e-6) / PROCESS_EVERY_N
                t_prev = t_now
            else:
                # Use last result for skipped frames
                if last_result is None:
                    continue
                annotated     = last_result
                depth_colormap = last_depth

        else:
            # Paused — just redisplay last frame
            if last_result is None:
                continue
            annotated      = last_result
            depth_colormap = last_depth

        # ── Build display ──────────────────────────
        display = annotated.copy()
        draw_fps(display, fps)

        # Pause indicator
        if paused:
            cv2.putText(display, "PAUSED — Press P to resume",
                        (10, display.shape[0]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        if show_depth and last_depth is not None:
            # Resize depth to match frame height
            dh, dw = display.shape[:2]
            depth_resized = cv2.resize(depth_colormap, (dw, dh))

            # Add header strips
            header_h = 28
            rgb_hdr = np.zeros((header_h, dw, 3), np.uint8)
            dep_hdr = np.zeros((header_h, dw, 3), np.uint8)
            cv2.putText(rgb_hdr, "RGB + Detection + 2D/3D Label",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
            cv2.putText(dep_hdr, "MiDaS Depth Map (estimated)",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

            left  = np.vstack([rgb_hdr, display])
            right = np.vstack([dep_hdr, depth_resized])
            combined = np.hstack([left, right])
        else:
            combined = display

        # Resize for display window
        target_w = DISPLAY_WIDTH
        h, w = combined.shape[:2]
        scale = target_w / w
        combined_display = cv2.resize(
            combined, (target_w, int(h * scale)))

        cv2.imshow("Smart Depth Vision — Live Demo  [Q=Quit S=Save D=Depth P=Pause]",
                   combined_display)

        # ── Key controls ───────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:   # Q or ESC
            print("\n[Exit] Closing...")
            break

        elif key == ord('s'):              # S — Save frame
            save_count += 1
            fname = save_dir / f"capture_{save_count:04d}.jpg"
            cv2.imwrite(str(fname), combined)
            print(f"  [Saved] {fname}")

        elif key == ord('d'):              # D — Toggle depth
            show_depth = not show_depth
            print(f"  [Depth] {'ON' if show_depth else 'OFF'}")

        elif key == ord('p'):              # P — Pause
            paused = not paused
            print(f"  [{'Paused' if paused else 'Resumed'}]")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Done] Session ended.")
    print(f"  Frames processed : {frame_count}")
    print(f"  Captures saved   : {save_count}")
    if save_count > 0:
        print(f"  Saved to         : {SAVE_PATH}")


if __name__ == "__main__":
    main()
