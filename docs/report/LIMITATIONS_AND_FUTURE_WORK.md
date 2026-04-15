# Limitations and Future Work

## Current Limitations

1. YOLO detections can still be noisy and may create duplicate boxes.
2. The current fusion stage is mostly heuristic instead of fully learned.
3. Screen and mirror understanding is still incomplete in very complex scenes.
4. The system has stronger qualitative behavior than formal research-grade benchmarking.

## Strong Future Work Directions

1. Build a custom dataset for:
   - real object
   - phone screen
   - laptop screen
   - television
   - poster
   - mirror

2. Train a dedicated fusion classifier using:
   - detector features
   - monocular depth features
   - CLIP embeddings
   - temporal context

3. Add video tracking and temporal smoothing.

4. Add a mirror-specific reasoning branch.

5. Compare multiple depth backbones and report speed-versus-quality trade-offs.

6. Extend evaluation to a custom test set designed specifically for this capstone problem.
