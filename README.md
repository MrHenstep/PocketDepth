# PocketDepth

Knowledge distillation for lightweight monocular depth estimation on embedded devices.

## Goal

State-of-the-art depth estimation models (Depth Anything v2, MiDaS v3.1) produce excellent results but are too large to run in real time on mobile or embedded hardware. Smaller models like MiDaS v2 Small are fast enough but significantly less accurate. This project aims to bridge that gap by using a large model as a teacher to train a much smaller student model — targeting MiDaS v2 Small scale or a bespoke lightweight ViT — that can run on-device while outperforming existing small models.

This is a continuation of depth estimation research from my [MSc dissertation work](https://github.com/MrHenstep/MyVelocityApp_ARCore), where depth model quality was found to be the binding constraint on velocity estimation accuracy on mobile devices.

## Status

**Work in progress.** Project scaffolding and training pipeline are in place; currently working through dataset storage and preparation before training runs begin.

## Approach

1. Generate pseudo ground-truth depth maps from a large teacher model (Depth Anything v2) over a standard dataset
2. Train a small student model to reproduce the teacher's outputs
3. Benchmark the student against MiDaS v2 Small on accuracy, latency, and model size

## Project Structure

```
├── src/           # Model definitions and training code
├── configs/       # Training configuration files
├── scripts/       # Data preparation and evaluation scripts
├── checkpoints/   # Saved model weights
├── tests/         # Unit tests
└── assets/        # Documentation assets
```

## Requirements

See `requirements.txt`.
