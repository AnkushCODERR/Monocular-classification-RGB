# Recommended Model Stack

This repository has several experiments. The best practical default stack to continue from is:

- Detector: `YOLOv8n` for live speed, `YOLOv8m` for better detection quality when lower FPS is acceptable
- Depth: `Depth Anything V2 Small`
- Semantics: `CLIP ViT-B/32` as an optional semantic helper

## Why This Is The Best Base

### Depth Anything V2 over MiDaS

Depth Anything V2 is the strongest path already present in this repository because it gives better depth quality and is easier to keep consistent with later training.

### YOLOv8n as the live default

You already have local weights for both `yolov8n.pt` and `yolov8m.pt`.

- `yolov8n` is better for webcam speed
- `yolov8m` is better for offline accuracy-focused demos

### CLIP as support, not replacement

CLIP should help with:

- living vs non-living
- ambiguous 2D vs 3D cases

But the main 2D vs 3D decision should still come from geometry:

- depth variation
- plane-fit residual
- center versus border depth contrast
