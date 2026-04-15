# Results and Analysis

This section should be completed after running:

```powershell
python -m evaluation.run_nyu_evaluation --max-images 300
```

## Metrics To Report

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Per-Class Accuracy

## Suggested Discussion Points

### Overall Performance

Discuss whether the system is better at recognizing 3D objects or 2D displayed content.

### Confusion Matrix

Explain:

- False Positives: 2D objects predicted as 3D
- False Negatives: 3D objects predicted as 2D

### Per-Class Analysis

Identify:

- which classes are easiest
- which classes are hardest
- why some classes create ambiguity

### Qualitative Analysis

Include:

- a real person correctly classified as 3D living
- a person on a phone correctly classified as 2D non-living
- examples of remaining failures

## Research Interpretation

Focus on the fact that the project is not just object recognition.
It is scene interpretation using geometry plus semantics plus context.
