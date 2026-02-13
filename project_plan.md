# PocketDepth — Implementation Plan
## Monocular Depth Estimation: Knowledge Distillation & Benchmarking

**Date:** 12 February 2026
**Hardware:** Linux, NVIDIA RTX 3090 (24GB VRAM), ~15GB free disk
**Access:** VSCode Remote SSH (supports inline graphics)

---

## Overview

PocketDepth uses SOTA monocular depth estimation models in two roles:

1. **Benchmarks** — baselines to compare smaller models against.
2. **Teachers** — generators of pseudo-ground-truth depth maps on
   unlabelled images, used as training targets for student models.

Smaller "pocket" models (MiDaS v2.0 Small, and later custom
architectures) are trained on pseudo-GT and benchmarked against the
teachers. The codebase is modular and config-driven: datasets, models,
losses, and metrics are interchangeable via YAML configuration.

---

## Project Structure

| Directory              | Role                          |
|------------------------|-------------------------------|
| src/models/reference/  | SOTA teacher model wrappers   |
| src/models/custom/     | Student architectures         |
| src/datasets/          | Dataset classes               |
| src/pipeline/          | Pseudo-GT generation          |
| src/training/          | Training loop                 |
| src/losses/            | Loss functions                |
| src/metrics/           | Evaluation metrics            |
| src/benchmark/         | Model benchmarking            |
| src/config/            | Config loading                |
| src/utils/             | Shared utilities              |
| configs/               | YAML config files             |
| scripts/               | CLI entry points              |
| checkpoints/           | Saved model weights           |
| data/                  | Raw and processed datasets    |
| outputs/               | Benchmark results + pseudo-GT |

---

## Design Principles

- **Uniform model interface:** Every model (teacher or student)
  exposes the same predict(image) -> depth API, making them
  fully interchangeable in training, generation, and benchmarking.

- **Config-driven:** Switching datasets, models, losses, or
  hyperparameters requires only a YAML change, not code changes.

- **Modular composition:** Training, benchmarking, and pseudo-GT
  generation are composed from the same building blocks.

---

## Phased Implementation Schedule

### Phase 0: Foundation
Config system, utilities, project plumbing.

Steps:
  1. Create __init__.py files throughout src/.
  2. Implement config loader in src/config/ — reads YAML, merges
     defaults, exposes a dict-like object.
  3. Implement core utilities in src/utils/ — device selection,
     logging setup, depth map I/O (save/load as PNG16 or .npy),
     visualization (inline display + save to file).
  4. Write starter YAML configs in configs/.

Test: Unit tests that load a config, save/load a dummy depth map,
and produce a visualization. Run via pytest tests/.

---

### Phase 1: Reference Model Wrappers
Get SOTA models running with a uniform interface.

Steps:
  1. Define common model interface in src/models/base.py — abstract
     base class with predict(image) -> depth and metadata.
  2. Wrap one reference model (e.g. Depth Anything V2 Small/Base
     via HuggingFace transformers). Verify on 3090.
  3. Add a second reference wrapper (e.g. MiDaS v3.1 DPT-Large
     via torch.hub) to validate the interface generalises.
  4. Add model registry/factory in src/models/__init__.py.

Test: Load each reference model by name from config, run inference
on a single test image, save and display output depth maps. Assert
consistent output shape/dtype across models.

Implementation plan for the "single test image" run:
  1. Add one canonical test image at data/raw/test/phase1_sample.jpg
     (fixed asset used across models for repeatable outputs).
  2. Add inference config at configs/inference/phase1_test_image.yaml
     containing:
     - model name (registry key),
     - image path,
     - output directory (outputs/benchmarks/phase1_test_image/),
     - device override (cuda/cpu),
     - visualisation options.
  3. Add script scripts/run_single_image_inference.py that:
     - loads config,
     - instantiates model via model factory,
     - loads image and runs predict(image),
     - saves raw depth (.npy) + visual depth PNG,
     - prints output metadata (shape, dtype, min/max).
  4. Support running both reference models from CLI by switching
     only config model name (no code changes).
  5. Add tests in tests/test_phase1_single_image.py to verify:
     - script/model path resolution from config,
     - output files are created,
     - outputs are 2D depth arrays with consistent dtype contract,
     - visualisation file is generated.
  6. Add a short reproducible command in README/project docs, e.g.:
     python scripts/run_single_image_inference.py --config
     configs/inference/phase1_test_image.yaml
     and note expected output location.

---

### Phase 2: Datasets
Load real depth data for evaluation.

Steps:
  1. Define base dataset class in src/datasets/base.py — common
     transforms, split logic, __getitem__ contract.
  2. Implement NYUv2 dataset class (~4GB, fits on disk).
  3. Add dataset registry/factory in src/datasets/__init__.py.
  4. Write dataloader utility with standard batching/pinning.

Test: Instantiate dataset from config, iterate samples, assert
correct shapes/dtypes/value ranges. Visualise sample pairs.

---

### Phase 3: Metrics & Benchmarking
Evaluate reference models to establish baselines.

Steps:
  1. Implement standard depth metrics in src/metrics/ — AbsRel,
     SqRel, RMSE, RMSE_log, delta thresholds (1.25/1.25^2/1.25^3).
  2. Build benchmark runner in src/benchmark/ — model + dataset
     via config, computes metrics, saves results table to
     outputs/benchmarks/.
  3. Write scripts/benchmark.py CLI entry point.

Test: Benchmark reference models on NYUv2. Compare to published
results as a sanity check. First end-to-end pipeline test.

---

### Phase 4: Pseudo-GT Generation
Use reference models to label unlabelled images.

Steps:
  1. Build generation pipeline in src/pipeline/ — iterate dataset
     images, run reference model, save depth maps to
     outputs/pseudo_gt/.
  2. Write scripts/generate_pseudo_gt.py CLI entry point.
  3. Add pseudo-GT dataset class in src/datasets/ that reads back
     generated image-depth pairs for training.

Test: Generate pseudo-GT for a small image set. Load back via
dataset class, verify shapes. Visualise samples. Monitor disk use.

---

### Phase 5: Losses & Training Loop
Train student models.

Steps:
  1. Implement depth losses in src/losses/ — scale-invariant log
     loss, gradient-matching loss, berHu. Each a standalone
     nn.Module.
  2. Build Trainer class in src/training/ — generic loop with
     configurable model/dataset/loss/optimizer/scheduler.
     Checkpointing to checkpoints/, TensorBoard logging,
     validation.
  3. Write scripts/train.py CLI entry point.

Test: Overfit a tiny model on a handful of pseudo-GT samples
(loss should approach zero). Verify checkpoint save/load
round-trip. Confirm TensorBoard logs are written.

---

### Phase 6: First Student Model
MiDaS v2.0 Small as baseline student.

Steps:
  1. Wrap MiDaS v2.0 Small in src/models/custom/ using the same
     base interface.
  2. Train on pseudo-GT using Phase 5 training loop.
  3. Benchmark trained student against reference models using
     Phase 3 pipeline.

Test: Full train -> benchmark cycle. Compare student vs teacher
metrics. Results to outputs/benchmarks/. Validates entire pipeline.

---

### Phase 7: Custom Architectures (future)
Design and train our own small models.

Deferred. Builds on all above with no new infrastructure.
New models go in src/models/custom/, trained and benchmarked
with existing tools.

---

## Dependency Graph

    Phase 0 (foundation)
      |-- Phase 1 (reference models)
      |     |-- Phase 3 (metrics & benchmark) <-- also needs Phase 2
      |     +-- Phase 4 (pseudo-GT generation)
      +-- Phase 2 (datasets)
            |-- Phase 3
            +-- Phase 4
                  +-- Phase 5 (losses & training) <-- also needs Phase 0,2
                        +-- Phase 6 (first student)
                              +-- Phase 7 (custom architectures)

---

## Disk Budget

| Item                         | Estimated Size |
|------------------------------|---------------|
| NYUv2 dataset                | ~4 GB         |
| Reference model weights      | ~2-4 GB       |
| Pseudo-GT outputs            | ~1-3 GB       |
| Checkpoints                  | ~0.5 GB       |
| **Total**                    | **~8-12 GB**  |

Fits within 15GB with headroom. Larger datasets (e.g. KITTI)
will require freeing space or using subsets.