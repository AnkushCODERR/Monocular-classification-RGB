# Smart Depth Vision

Smart Depth Vision is a monocular computer-vision project that tries to reason like a human observer.

The system uses a normal RGB camera and predicts whether a detected entity is:

- a real physical `3D` object in the scene
- a flat `2D` representation shown on a phone, laptop, TV, poster, or similar surface

It also performs scene-aware `living` vs `non-living` classification, where a real person in front of the camera should be treated differently from a person displayed inside a phone screen.

## Main Features

- live webcam demo
- monocular depth estimation
- YOLO-based object detection
- fusion reasoning for `2D` vs `3D`
- context-aware `living` vs `non-living`
- Streamlit presentation app for demo and explanation
- evaluation workflow for report-ready metrics

## Project Structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit presentation and demo app |
| `live_demo.py` | Live webcam inference script |
| `smart_depth_vision/` | Main package with config, model loading, pipeline, reasoning, and visualization |
| `evaluation/` | Evaluation scripts and report generation |
| `docs/report/` | Methodology, results, outline, and future-work templates |
| `results/` | Generated outputs such as evaluation summaries |
| `extracted/` | Dataset folders used for evaluation |
| `archive_old_experiments/` | Older experimental scripts kept only for reference |

## Requirements

- Python `3.10` recommended
- Windows, Linux, or macOS
- webcam for `live_demo.py`
- internet on first model download if weights are not already cached
- optional GPU for faster inference

## Installation

### Windows PowerShell

```powershell
cd C:\path\to\Capstone_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
cd /path/to/Capstone_project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run The Live Demo

```powershell
python live_demo.py
```

What you should see:

- webcam window opens
- RGB view and depth view appear together
- detections are labeled with object name, `2D/3D`, and `living/non-living`

## Run The Presentation App

```powershell
streamlit run app.py
```

The app includes:

- project overview
- theory
- model pipeline
- model stack explanation
- research metrics page
- interactive demo page
- results and future-work section

## Run Evaluation

```powershell
python -m evaluation.run_nyu_evaluation --max-images 300
```

This generates:

- `results/evaluation/summary.json`
- `results/evaluation/detailed_results.json`
- `results/evaluation/detailed_results.csv`
- `results/evaluation/evaluation_report.md`
- mirrored copies inside `results/evaluation/latest/`

## Dataset Note

Evaluation expects the dataset folders to exist locally:

- `extracted/images`
- `extracted/labels`

If you do not have the dataset, the app and live demo can still run, but evaluation will not.

## Model Note

The project currently prefers:

- `YOLOv8n`
- `Depth Anything V2 Small`
- fallback to `MiDaS DPT Hybrid`

If local model files are unavailable, the project may try cached or fallback backends depending on what exists in the environment.

## What To Upload To GitHub

Recommended:

- `app.py`
- `live_demo.py`
- `smart_depth_vision/`
- `evaluation/`
- `docs/`
- `README.md`
- `requirements.txt`
- `.gitignore`

Usually do not upload:

- `__pycache__/`
- `.ultralytics/`
- large dataset folders
- generated results unless you want example outputs
- large model weight files unless you intentionally want them in the repo

## Known Limitations

- detector mistakes can still affect final reasoning
- duplicate detections may appear in difficult scenes
- mirror reasoning is still weaker than screen reasoning
- the fusion stage is still mostly heuristic rather than fully learned

## Future Work

- custom dataset for real object vs screen object vs mirror vs poster
- learned fusion classifier
- temporal tracking for video stability
- deeper mirror-specific reasoning
- larger benchmarking and ablation studies

## Troubleshooting

### Webcam does not open

- check camera permissions
- confirm the correct webcam index in the config if needed

### Inference is slow

- CPU execution is supported but slower
- GPU will improve performance significantly

### Evaluation fails

- confirm `extracted/images` and `extracted/labels` exist
- make sure models are available locally or can be downloaded on first run

## Report Support

Use these files while writing the report:

- `docs/report/METHODOLOGY.md`
- `docs/report/RESULTS_AND_ANALYSIS.md`
- `docs/report/REPORT_OUTLINE.md`
- `docs/report/LIMITATIONS_AND_FUTURE_WORK.md`
