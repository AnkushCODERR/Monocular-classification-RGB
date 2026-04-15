# Evaluation Workflow

This folder contains the research-style evaluation workflow for Smart Depth Vision.

## What It Produces

Running the evaluation script creates:

- `summary.json`
- `detailed_results.json`
- `detailed_results.csv`
- `evaluation_report.md`

It also mirrors the newest run into:

- `results/evaluation/latest/`

## Recommended Command

```powershell
python -m evaluation.run_nyu_evaluation --max-images 300
```

## Dataset Assumption

The script expects the extracted NYU dataset inside:

- `extracted/images`
- `extracted/labels`

## Why This Matters

These files are intended for:

- report writing
- viva preparation
- results and analysis section
- per-class error discussion
- confusion matrix reporting
