# Methodology

## System Goal

The goal of Smart Depth Vision is to determine whether an observed scene entity is physically present as a 3D object or displayed as a 2D representation, using only a single RGB camera.

## Core Pipeline

1. Capture RGB frame from a normal camera.
2. Detect candidate objects using YOLO.
3. Predict monocular depth map using Depth Anything V2 or MiDaS DPT Hybrid.
4. Extract region-level geometric cues:
   - depth standard deviation
   - plane-fit residual
   - center-versus-border depth contrast
5. Use CLIP as semantic support for object-name refinement and contextual interpretation.
6. Apply custom fusion reasoning rules.
7. Assign final labels:
   - 2D or 3D
   - living or non-living

## Why Fusion Is Needed

Detection alone cannot decide physical presence.
Depth alone cannot reliably handle screens and realistic displayed images.
Therefore the project uses a fusion strategy combining geometry, semantics, and scene context.

## Living vs Non-Living Logic

The system uses hierarchical logic:

- If a detection is inside a phone, laptop, monitor, or TV region, it is treated as displayed content.
- Displayed content is pushed toward 2D.
- If the physical scene entity is 2D displayed content, its life-status is treated as non-living in the scene.

## Current Technical Nature

The project currently uses a hybrid approach:

- pretrained models for detection and depth estimation
- optional CLIP semantic support
- custom fusion reasoning rules

This makes the project practical, explainable, and suitable for future replacement with a trained fusion head.
