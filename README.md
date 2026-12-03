# Hand Pose Failure Analysis

**Status: work in progress. No results yet.** This README will be updated with real numbers as each phase is completed.

## Goal
Find out *where and why* 3D/2D hand pose estimation fails on hard footage (motion blur, occlusion, low resolution, noise), and measure whether training choices can make a model more robust. The aim is a reproducible evaluation, not a new state-of-the-art model.

## Why
Egocentric and wearable-camera footage is messy: hands disappear behind objects and motion blur hides detail. Headline benchmark scores rarely show how a model behaves under these conditions, so this project measures failure rates directly.

## Plan
- [x] **Phase 0: Evaluation harness.** Controlled degradations (motion blur, occlusion with known occluded joints, downscaling, noise), normalised metrics, and unit tests.
- [ ] **Phase 1: Baseline benchmark.** Evaluate an off-the-shelf model (MediaPipe Hands) on a public dataset (FreiHAND) under each degradation. Report detection rate, failure rate, PCK, and error on occluded vs. visible joints.
- [ ] **Phase 2: Train a small baseline.** A compact PyTorch heatmap model trained from scratch on the same data, evaluated with the same harness.
- [ ] **Phase 3: Robustness training.** Retrain with blur and occlusion augmentation; compare against Phase 2 and the off-the-shelf model.
- [ ] **Phase 4: Failure analysis write-up.** Categorise failures, show example cases, and state limitations.

## Metrics
Errors are normalised by hand size (diagonal of the ground-truth keypoint bounding box).
- **PCK@0.1:** fraction of joints within 0.1 x hand size.
- **Detection rate:** fraction of images where a hand is found.
- **Failure rate:** images with no detection or fewer than half of joints accurate.
- **Occluded vs. visible joint error:** for the occlusion condition, where the hidden joints are known.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                   # run unit tests
python scripts/run_benchmark.py --data data/FreiHAND --n 500
```
Download FreiHAND separately and check its licence terms. The `data/` folder is git-ignored.

## Known caveats
- The MediaPipe wrapper targets the classic `mediapipe.solutions.hands` API and may need changes for newer versions.
- Joint order is assumed to match between MediaPipe and FreiHAND; verify on sample images.
- Degradations are synthetic approximations of real footage.

## Layout
```
src/handpose/   degradations, metrics, dataset loader, model wrappers
scripts/        benchmark runner
tests/          unit tests
results/        output CSVs and figures
```

## License
MIT
