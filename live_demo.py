"""
SMART DEPTH VISION - Unified live webcam demo.
Run: python live_demo.py
"""

from pathlib import Path

import cv2

from smart_depth_vision import LiveDemoConfig
from smart_depth_vision.pipeline import SmartDepthPipeline


def main() -> None:
    project_root = Path(__file__).resolve().parent
    config = LiveDemoConfig()
    pipeline = SmartDepthPipeline(config, project_root)

    cap = cv2.VideoCapture(config.runtime.webcam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.display.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.display.camera_height)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    save_dir = config.resolve_save_dir(project_root)
    save_dir.mkdir(parents=True, exist_ok=True)

    show_depth = True
    paused = False
    frame_count = 0
    save_count = 0
    last_result = None

    window_title = f"{config.display.window_title}  [Q Quit | D Depth | S Save | P Pause]"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break

            frame_count += 1
            if frame_count % config.runtime.process_every_n == 0 or last_result is None:
                last_result = pipeline.process_frame(frame, show_depth=show_depth)

        if last_result is None:
            continue

        combined = last_result.combined
        scale = config.display.display_width / max(combined.shape[1], 1)
        display = cv2.resize(combined, (config.display.display_width, int(combined.shape[0] * scale)))
        cv2.imshow(window_title, display)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:
            break
        if key in [ord("d"), ord("D")]:
            show_depth = not show_depth
            last_result.combined = pipeline.build_combined_view(
                last_result.annotated_rgb,
                last_result.depth_colormap,
                show_depth=show_depth,
            )
        if key in [ord("p"), ord("P")]:
            paused = not paused
        if key in [ord("s"), ord("S")]:
            save_count += 1
            save_path = save_dir / f"capture_{save_count:04d}.jpg"
            cv2.imwrite(str(save_path), combined)
            print(f"[Saved] {save_path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"[Done] Frames: {frame_count} | Saved: {save_count}")


if __name__ == "__main__":
    main()
