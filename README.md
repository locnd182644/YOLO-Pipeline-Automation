<div align="center">

# 🤖 YOLO Auto-Training Pipeline

**A self-improving object detection training pipeline**

Drop images in → Auto-label → Human review → Train → Evaluate → Promote — fully automated.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/Ultralytics-YOLOv11-FF6600?logo=ultralytics&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![DVC](https://img.shields.io/badge/DVC-3.50%2B-945DD6?logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.12%2B-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](https://github.com/features/actions)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Data Flow](#-data-flow)
- [Directory Structure](#-directory-structure)
- [Installation](#-installation)
- [Usage Guide](#-usage-guide)
- [Script Reference](#-script-reference)
- [Configuration](#-configuration)
- [Versioning Scheme](#-versioning-scheme)
- [Three Safety Rails](#-three-safety-rails)
- [Monitoring & Observability](#-monitoring--observability)
- [Troubleshooting](#-troubleshooting)
- [Hard Rules](#-hard-rules)
- [Data Policy](#-data-policy)
- [Documentation](#-documentation)

---

## 🎯 Overview

This pipeline automates the full lifecycle of training a YOLO object detection model:

```
New images → Auto-label → Human review → Merge dataset → Train → Evaluate → Promote
```

**Key features:**

| | Feature |
|---|---|
| 🔄 | **Closed-loop** — the promoted model auto-labels the next batch |
| 🛡️ | **3 safety rails** — guards against label drift, metric regression, and schema corruption |
| 👤 | **Only 1 manual step** — humans only review images the model is uncertain about |
| 📦 | **Full reproducibility** — every dataset + model is tagged and can be checked out |
| 🚫 | **Never trains from scratch** — always fine-tunes from the current production model |

**Tech stack:**

| Technology | Role |
|---|---|
| **Python 3.10+** | Primary language |
| [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) | Model inference & training |
| [labelme](https://github.com/wkentaro/labelme) | Annotation tool |
| [DVC](https://dvc.org/) | Data versioning, pipeline DAG |
| [MLflow](https://mlflow.org/) | Experiment tracking |
| **GitHub Actions** (self-hosted GPU) | CI/CD pipeline |
| **S3** (or local directory) | DVC remote storage |

---

## 🏗️ System Architecture

```
                                            ┌────────────────┐
                                            │   Reviewer     │
                                            │ (labelme UI)   │
                                            └───────┬────────┘
                                              Gate  │ corrections
                                                    ▼
┌────────────┐   ┌────────────────────────┐   ┌─────────────────┐
│ raw images │──▶│ 01 autolabel           │──▶│ auto_accepted/  │──┐
└────────────┘   │  (current model)       │   │ needs_review/   │  │
                 └────────────────────────┘   └─────────────────┘  │
                                                                   │
┌──────────────────────────────────────────────────────────────────┘
│
▼
┌──────────────────────┐   ┌──────────────────────────┐
│ 02 convert labelme   │──▶│ 03 merge + version        │
│    → YOLO txt        │   │    (v{N}.{M} snapshot)    │
└──────────────────────┘   └──────────┬────────────────┘
                                      │
                                      ▼
                           ┌───────────────────────┐
                           │ 04 train              │
                           │  (fine-tune from      │
                           │   models/current)     │
                           └──────────┬────────────┘
                                      │
                                      ▼
                           ┌───────────────────────┐
                           │ 05 evaluate           │
                           │  on fixed holdout     │
                           └──────────┬────────────┘
                                      │
                       pass ◀─────────┴────────▶ fail (exit 1)
                        │                          │
                        ▼                          ▼
               flip models/current         keep old model,
               + dataset/model tags        surface metrics,
               + dvc push + git push       alert on-call
```

The system is built around **3 containment rails**:

1. **Label-drift rail** — Every low-confidence prediction must go through a human before touching training data.
2. **Metric-drift rail** — Every candidate model is measured against a fixed holdout; regression past the threshold blocks promotion.
3. **Schema-drift rail** — The class list is immutable within a MAJOR version; changing it requires relabeling all historical data.

---

## 🔄 Data Flow

An image moves through the pipeline via a strict **state machine** — state is encoded by the directory the file lives in, not a database:

```
data/raw/incoming/foo.jpg
    │  (01_autolabel.py)
    ├──▶ data/labeled/labelme_json/auto_accepted/foo.{jpg,json}
    │        │  (02_convert)
    │        └──▶ data/labeled/yolo_txt/foo.{jpg,txt}
    │                │  (03_merge)
    │                └──▶ data/datasets/v{N}/{images,labels}/{train,val}/foo.*
    │
    └──▶ data/labeled/labelme_json/needs_review/foo.{jpg,json}
             │  (human fix + move)
             └──▶ data/labeled/labelme_json/reviewed/foo.{jpg,json}
                      │  (02_convert)
                      └──▶ (same path as auto_accepted from here)

    data/raw/archive/foo.jpg  ◀── 01 moves the original here
```

**Key invariants:**

- A file **never** exists in two buckets at once.
- `needs_review/` is **terminal** without a human — no script reads from it.
- `archive/` is **append-only** — an immutable audit trail.
- Dataset snapshots are **append-only** — `v{N}.{M+1}` = `v{N}.{M}` ∪ new data.

---

## 📁 Directory Structure

```
yolo-pipeline/
├── data/
│   ├── raw/
│   │   ├── incoming/              # ← Drop new images here
│   │   └── archive/               # Processed originals (audit trail, never delete)
│   ├── labeled/
│   │   ├── labelme_json/
│   │   │   ├── auto_accepted/     # High-confidence auto-labels (conf ≥ 0.6)
│   │   │   ├── needs_review/      # Requires human review
│   │   │   └── reviewed/          # Human-reviewed and corrected
│   │   └── yolo_txt/              # Labels converted to YOLO format
│   └── datasets/
│       ├── holdout_test/          # ⚠️ FIXED TEST SET — DO NOT MODIFY
│       └── v{MAJOR}.{MINOR}/      # Versioned dataset snapshot
│           ├── images/{train,val}/
│           ├── labels/{train,val}/
│           └── data.yaml
├── models/
│   ├── v{MAJOR}.{MINOR}/best.pt   # Model weights per version
│   └── current -> v{X}.{Y}/      # Symlink → current production model
├── scripts/
│   ├── 01_autolabel.py            # Auto-label + confidence routing
│   ├── 02_convert_labelme_to_yolo.py
│   ├── 03_merge_and_version.py    # Merge dataset + create new version
│   ├── 04_train.py                # Fine-tune model
│   └── 05_evaluate.py             # Regression gate
├── configs/
│   ├── autolabel.yaml             # Confidence thresholds, class list, paths
│   └── training.yaml              # Hyperparameters, MLflow, evaluation
├── tests/                         # pytest unit tests
├── docs/
│   ├── architecture.md
│   ├── user_manual.md
│   ├── runbook.md
│   └── data_policy.md
├── .github/workflows/retrain.yml  # CI/CD pipeline
├── dvc.yaml                       # DVC pipeline DAG
├── params.yaml                    # Current versions (prev/new)
└── requirements.txt
```

---

## ⚙️ Installation

### Prerequisites

- Python **3.10+**
- **GPU** (strongly recommended; required on the CI runner)
- **Git** + **DVC**

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd yolo-pipeline

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure the DVC remote

```bash
# Local directory (dev):
dvc remote modify localremote url /path/to/your/dvc-remote

# S3 (production):
dvc remote add -d s3remote s3://your-bucket/yolo-pipeline

# Pull existing data:
dvc pull
```

### 3. Finalize the holdout test set *(one-time — IRREVERSIBLE)*

```
data/datasets/holdout_test/
├── images/      # *.jpg | *.png
├── labels/      # YOLO *.txt, one per image
└── data.yaml    # standalone file — NOT a symlink to a versioned data.yaml
```

```bash
dvc add data/datasets/holdout_test
git add data/datasets/holdout_test.dvc
git commit -m "freeze holdout test set"
dvc push
```

> [!WARNING]
> After this point, **do not add or remove a single image**. Every mAP50 number ever produced for this project is anchored to the contents of this directory.

### 4. Bootstrap the first model (Cold Start)

<details>
<summary><b>Option A — Let the autolabeler cold-start (recommended)</b></summary>

```bash
# Drop images into incoming/, run autolabel
# Falls back to yolov11n.pt (COCO weights) → all images go to needs_review/
python scripts/01_autolabel.py

# Review all of needs_review/ with labelme, then run dvc repro
```

</details>

<details>
<summary><b>Option B — Hand-label a seed set first</b></summary>

```bash
# Place labeled image + JSON pairs into reviewed/
python scripts/02_convert_labelme_to_yolo.py
python scripts/03_merge_and_version.py --prev v0.0 --new v1.0
python scripts/04_train.py --data data/datasets/v1.0/data.yaml
```

</details>

Once `models/v1.0/best.pt` exists, register it as the production model:

```bash
ln -sfn v1.0 models/current
git add models/current && git commit -m "bootstrap models/current → v1.0"
git tag dataset-v1.0 model-v1.0
dvc push && git push --follow-tags
```

---

## 📖 Usage Guide

### Per-Cycle Workflow

This is the loop you run **every time a new batch of images arrives**:

#### Step 1 — Drop new images into `incoming/`

```bash
cp /path/to/new/batch/*.jpg data/raw/incoming/
```

Accepted formats: `.jpg`, `.jpeg`, `.png`, `.bmp`. Minimum resolution: **320px** on the short side.

#### Step 2 — Update `params.yaml`

```yaml
versions:
  prev: v1.1   # current version (what models/current points to)
  new:  v1.2   # version this cycle will produce
```

| Bump type | When to use | Example |
|---|---|---|
| **MINOR** | More data, same class list *(99% of cycles)* | `v1.1 → v1.2` |
| **MAJOR** | Class list changed (add / remove / rename) | `v1.1 → v2.0` |

#### Step 3 — Auto-label

```bash
python scripts/01_autolabel.py
```

The script runs inference using `models/current/best.pt` and routes each image to:

| Bucket | Condition | Next step |
|---|---|---|
| `auto_accepted/` | **Every** detection ≥ `CONF_HIGH` (0.6) | Trusted, no review needed |
| `needs_review/` | Any detection < `CONF_HIGH`, or 0 detections | **Human review required** |

Originals are **moved** (not copied) to `archive/`.

#### Step 4 — Human Review *(the only manual step)*

```bash
labelme data/labeled/labelme_json/needs_review/ \
    --labels configs/autolabel.yaml \
    --autosave
```

For each image:
1. Fix or add bounding boxes — **rectangles only** (polygons are rejected downstream).
2. Boxes must be **fully inside the image** (no clipping).
3. Move the image + JSON to `reviewed/` when done:

```bash
mv data/labeled/labelme_json/needs_review/foo.{jpg,json} \
   data/labeled/labelme_json/reviewed/
```

> [!IMPORTANT]
> A file only becomes training data after it leaves `needs_review/`. If you see a brand-new class not in `configs/autolabel.yaml` → **STOP**. Adding a class is a MAJOR bump that requires relabeling all history — read [data_policy.md](docs/data_policy.md) first.

#### Step 5 — Run the pipeline

```bash
dvc repro
```

DVC runs the DAG and **skips stages whose inputs haven't changed**:

| Stage | Script | Output |
|---|---|---|
| `convert` | `02_convert_labelme_to_yolo.py` | `data/labeled/yolo_txt/` |
| `merge` | `03_merge_and_version.py` | `data/datasets/v{NEW}/` |
| `train` | `04_train.py` | `models/v{NEW}/best.pt` + MLflow run |
| `evaluate` | `05_evaluate.py` | `runs/evaluate/v{NEW}.json` |

> [!NOTE]
> The `evaluate` stage is the gate: exits with **code 1** if `new_mAP50 < old_mAP50 − 0.01`.

#### Step 6 — Inspect the result

```bash
cat runs/evaluate/v1.2.json
```

```json
{
  "decision": "promote",
  "new_mAP50": 0.872,
  "old_mAP50": 0.865,
  "delta_mAP50": 0.007,
  "threshold": 0.01
}
```

| `decision` | Action |
|---|---|
| `"promote"` | Proceed to Step 7 |
| `"block"` | Read [runbook.md](docs/runbook.md) and investigate |

```bash
mlflow ui   # → http://localhost:5000
```

#### Step 7 — Promote the model

```bash
ln -sfn v1.2 models/current
git add params.yaml dvc.lock models/current
git commit -m "promote model v1.2"
git tag -a dataset-v1.2 -m "dataset v1.2"
git tag -a model-v1.2   -m "promoted model v1.2"
dvc push
git push origin main --follow-tags
```

`models/current/best.pt` is now the new model — it will auto-label the next batch. **The loop is closed.**

---

### Running via CI/CD (GitHub Actions)

1. **GitHub → Actions → `retrain` → Run workflow**
2. Fill in `prev_version` and `new_version` (e.g. `v1.1`, `v1.2`)
3. The self-hosted GPU runner automatically runs Steps 5–7

If the gate fails: no symlink flip, no tags, no `dvc push`. The previous model keeps serving. The eval JSON is uploaded as a build artifact for inspection.

---

## 📜 Script Reference

### `01_autolabel.py` — Auto-label & route

| | Details |
|---|---|
| **Input** | `data/raw/incoming/`, current model, `configs/autolabel.yaml` |
| **Output** | labelme JSON + image → `auto_accepted/` or `needs_review/`; original → `archive/` |
| **`CONF_LOW` (0.25)** | Noise floor — detections below this are dropped before routing |
| **`CONF_HIGH` (0.6)** | Trust threshold — **all** detections must clear this to enter `auto_accepted/` |
| **0 detections** | Always → `needs_review/` (strong model drift signal) |
| **Exit code 2** | Model not found (bootstrap problem); exit 1 = normal error |

### `02_convert_labelme_to_yolo.py` — Format conversion

| | Details |
|---|---|
| **Input** | `labelme_json/{auto_accepted,reviewed}/`, `configs/autolabel.yaml` |
| **Output** | `yolo_txt/` with paired `.jpg` + `.txt` files |
| **Whitelist** | Only reads from `auto_accepted/` and `reviewed/` — hardcoded, not filtered; `needs_review/` can never be read by accident |
| **Bbox math** | Normalizes to YOLO center-x/center-y/width/height in [0, 1]; invalid boxes raise immediately |
| **No partial success** | If any file fails, the script reports all failures and exits; CI must not proceed |

### `03_merge_and_version.py` — Merge dataset & version

| | Details |
|---|---|
| **Input** | Previous dataset snapshot, `yolo_txt/`, `configs/autolabel.yaml`, version strings |
| **Output** | New dataset directory with `data.yaml`; existing train/val assignments preserved |
| **Determinism** | Hashes `f"{seed}:{stem}"` → same file + same seed → same split forever |
| **No overwrite** | If `v{NEW}/` already exists → hard fail immediately |

**Class-list enforcement:**

| | Classes unchanged | Classes changed |
|---|:---:|:---:|
| **Minor bump** | ✅ Proceed | ❌ Error: MAJOR required |
| **Major bump** | ❌ Error: MAJOR is reserved for class changes | Requires `--allow-major` |

### `04_train.py` — Fine-tune model

| | Details |
|---|---|
| **Input** | `data/datasets/v{NEW}/data.yaml`, `configs/training.yaml` |
| **Output** | `models/v{NEW}/best.pt`, MLflow run (params + metrics + artifact) |
| **Never from scratch** | Loads `models/current/best.pt`; if missing → falls back to `yolov11n.pt` with a loud `COLD START` log |
| **Does not flip symlink** | Promotion is CI's responsibility, contingent on the evaluate gate |

### `05_evaluate.py` — Regression gate

| | Details |
|---|---|
| **Input** | New weights, old weights, `configs/training.yaml`, holdout `data.yaml` |
| **Output** | `runs/evaluate/v{NEW}.json` with `{new, old, delta_mAP50, decision, threshold}` |
| **Gate math** | `new_mAP50 ≥ old_mAP50 − THRESHOLD` → promote; otherwise → block |
| **First run** | If `--old` is absent, logs a warning and passes (nothing to regress against) |
| **Exit code** | `0` = promote, `1` = block |

---

## ⚙️ Configuration

### `configs/autolabel.yaml`

```yaml
CONF_HIGH: 0.6                      # Trust threshold
CONF_LOW: 0.25                      # Noise floor
imgsz: 640                          # Inference image size
device: '0'                         # '0' = GPU 0, 'cpu' = CPU
iou: 0.5                            # NMS IoU threshold
max_det: 300                        # Max detections per image
pretrained_fallback: models/yolo11n.pt
classes:                            # ← SINGLE SOURCE OF TRUTH for class list
  - Screw
  - Hole
paths:
  incoming: data/raw/incoming
  archive: data/raw/archive
  auto_accepted: data/labeled/labelme_json/auto_accepted
  needs_review: data/labeled/labelme_json/needs_review
  reviewed: data/labeled/labelme_json/reviewed
```

> [!CAUTION]
> Changing `classes` is a **MAJOR bump** — requires relabeling all historical data.

### `configs/training.yaml`

```yaml
training:
  epochs: 50
  imgsz: 640
  batch: 16
  optimizer: AdamW
  lr0: 0.001
  lrf: 0.01
  patience: 10
  workers: 8
  device: 0
  seed: 42
  pretrained_fallback: models/yolo11n.pt
evaluation:
  threshold: 0.01                   # Regression gate tolerance (mAP50)
  imgsz: 640
  device: 0
  holdout_data_yaml: data/datasets/holdout_test/data.yaml
mlflow:
  tracking_uri: file:./mlruns
  experiment_name: yolo-auto-training
paths:
  models_dir: models
  current_symlink: models/current
  runs_dir: runs/train
  datasets_dir: data/datasets
```

### `params.yaml`

```yaml
versions:
  prev: v1.1   # current version that models/current points to
  new:  v1.2   # version this cycle will produce
```

Edit before each cycle. DVC interpolates these values into stage commands.

---

## 📌 Versioning Scheme

Format: `v{MAJOR}.{MINOR}` — applied to both dataset and model simultaneously (**always in pairs**).

| Type | When | Impact |
|---|---|---|
| **MINOR bump** `v1.1 → v1.2` | More data, same class list | Safe to fine-tune from previous checkpoint |
| **MAJOR bump** `v1.1 → v2.0` | Class list changed | Requires relabeling all history + cold start |

CI always produces a **synchronized tag pair**: `dataset-v1.2` and `model-v1.2`.

```bash
# Reproduce any past version
git checkout dataset-v1.2 && dvc checkout

# Compare metrics between two versions
dvc metrics diff dataset-v1.1 dataset-v1.2

# View full promotion history
jq '.decision, .delta_mAP50' runs/evaluate/v*.json
```

---

## 🛡️ Three Safety Rails

### Rail 1: Label-drift

The pipeline cannot proceed on images that haven't been human-verified:

- Any detection < `CONF_HIGH` → image goes to `needs_review/`
- `03_merge_and_version.py` only reads from the hardcoded whitelist `{auto_accepted, reviewed}` — this is a code invariant, not a convention
- `needs_review/` **cannot** enter training data without a human

### Rail 2: Metric-drift

A new model must prove it is not worse than the current one:

- `05_evaluate.py` scores both the new and old model against the **fixed holdout**
- `new_mAP50 < old_mAP50 − 0.01` → exit 1 → CI blocks promotion entirely
- The threshold is a *tolerance*, not an *improvement requirement* — allows noise-level drops but vetoes real regression

### Rail 3: Schema-drift

The class list cannot change silently:

- `configs/autolabel.yaml` → `classes` is the single source of truth
- `03_merge_and_version.py` enforces: class change → MAJOR bump required
- Fine-tuning across a MAJOR bump will **silently corrupt** the model's class head → mandatory cold start

---

## 📊 Monitoring & Observability

### MLflow UI

```bash
mlflow ui   # → http://localhost:5000
```

View per-run params, metrics, and artifacts. Compare runs across versions with the built-in Compare view.

### Promotion history

```bash
# All promoted versions
git tag --list 'model-v*' --sort=-v:refname

# Promotion decision per version
jq '.decision, .delta_mAP50' runs/evaluate/v*.json

# Detailed report for a specific version
cat runs/evaluate/v1.2.json
```

### Most important health metric

```bash
ls data/labeled/labelme_json/needs_review/ | wc -l
```

If this number **grows unboundedly** → either reviewers are falling behind, or the model is drifting and `CONF_HIGH` needs inspection.

---

## 🔥 Troubleshooting

### Quick reference

| Symptom | Likely cause | Fix |
|---|---|---|
| `01`: `Model not found` | `models/current` symlink missing | Cold-start fallback should kick in; if not → stale script |
| All images go to `needs_review/` | Cold start (expected) or model drifting | If not cold start → check `CONF_HIGH`, data quality |
| `02`: `Label not in class list` | New class appeared in labelme JSON | Fix the JSON or trigger a MAJOR bump — read `data_policy.md` first |
| `03`: `Class list changed but minor bump` | Edited `classes` without MAJOR bump | Revert config or use `--new v(N+1).0 --allow-major` |
| `03`: `already exists — refusing to overwrite` | `data/datasets/v{NEW}/` already exists | Increment `new` version or delete the directory |
| `04` logs `COLD START` | Expected on first run; **unexpected** after that | Inspect `models/current` symlink before accepting the promote |
| `05` exit 1, `decision: block` | Real regression detected | Read [runbook.md](docs/runbook.md) § "mAP dropped under threshold" |
| `dvc pull` credential error | IAM / S3 credentials issue | Read [runbook.md](docs/runbook.md) § "CI fails at dvc pull" |
| `dvc status` still shows `train: modified` | Ultralytics writes `labels/*.cache` into dataset | Check `*.cache` rule in `.dvcignore`, re-run `dvc repro` |

### Roll back a bad promotion

```bash
# 1. Find the previous good version
git tag --list 'model-v*' --sort=-v:refname | head

# 2. Flip the symlink back
ln -sfn vA.B models/current

# 3. Verify
ls -l models/current

# 4. Commit and push
git commit -am "rollback to model-vA.B"
git push
```

> No `dvc push` needed — the old weights are already in the DVC remote.

### mAP dropped under threshold

1. Check `runs/evaluate/v{X}.json` — look at `delta_mAP50` and per-class metrics.
2. Inspect the new data: mislabeled images in `auto_accepted/`? Class imbalance?
3. Possible fixes: re-review a sample of `auto_accepted/`, raise `CONF_HIGH`, train for more epochs.
4. **Never disable the gate to force a promotion.**

### Accidentally added images to `holdout_test/`

```bash
# STOP — do not commit
git restore --staged data/datasets/holdout_test/
git checkout -- data/datasets/holdout_test/
dvc checkout data/datasets/holdout_test.dvc
```

> [!CAUTION]
> If the change was already committed and pushed, open an incident. All mAP50 metrics before and after that point are no longer directly comparable.

---

## 📏 Hard Rules

> [!IMPORTANT]
> Violating these rules will corrupt the integrity of the entire system.

| # | Rule | Reason |
|---|---|---|
| 1 | 🚫 **Fixed test set** — never add/remove images from `holdout_test/` | Every historical mAP50 is anchored here; changes make them incomparable |
| 2 | 🚫 **Never train from scratch** — `04_train.py` always fine-tunes from `models/current/best.pt` | A random cold-start wipes out months of accumulated fine-tuning |
| 3 | 🚫 **Human review gate** — never let `needs_review/` content into training data | Confident-but-wrong labels are a drift accelerant |
| 4 | 🚫 **Evaluation gate** — never lower the threshold to force a promotion | The gate exists to catch real regressions |
| 5 | 🚫 **Class list is immutable** — new class → MAJOR bump + relabel all history | Fine-tuning across a class-list change silently corrupts the model head |
| 6 | 🚫 **Never commit `.pt` weights or images to git** | Binary blobs belong in DVC, not git |
| 7 | 🚫 **Never change a threshold** without documenting the reason in the commit | Threshold changes are significant decisions that need an audit trail |

---

## 📋 Data Policy

### Privacy

- Do **not** accept images containing faces, license plates, or other PII without a documented legal basis.
- Per-image provenance is tracked via DVC tags. To honor a deletion request: find the tag → remove the file in a new dataset version → bump MINOR → retrain.

### Label spec

- Use **axis-aligned rectangles** only in labelme. Polygons and points are rejected by the converter.
- Bounding boxes **must lie fully inside the image** — no negative coords, no clipping past width/height.

### Acceptance criteria for new images

- **Format:** JPEG, PNG, or BMP (no HEIC — convert upstream).
- **Resolution:** ≥ 320px on the short side.
- **Content:** must match the domain the current model was trained on. New classes → escalate, do not merge silently.

### Class-list change procedure (MAJOR bump)

1. Re-label **all** historical images for the new/changed class.
2. Bump MAJOR (`vN.M → v(N+1).0`).
3. Run `03_merge_and_version.py` with `--allow-major`.
4. Update `configs/autolabel.yaml` `classes` in the **same commit**.
5. Full retraining required — fine-tuning across a class-list change silently corrupts the model head.

---

## 🧪 Tests

```bash
pytest tests/ -v
```

Unit tests cover the convert (`02_`) and merge (`03_`) logic.

---

## 📚 Documentation

| File | Description |
|---|---|
| [docs/architecture.md](docs/architecture.md) | System architecture, decision log (why DVC over Git-LFS, why MLflow, why numbered scripts…) |
| [docs/user_manual.md](docs/user_manual.md) | Full usage guide, configuration reference, troubleshooting |
| [docs/runbook.md](docs/runbook.md) | Rollback procedure, CI failures, mAP drops, holdout incidents |
| [docs/data_policy.md](docs/data_policy.md) | Privacy, label spec, acceptance criteria, class-list change procedure |

---

## 🔗 Quick Reference

```bash
# ── Setup ────────────────────────────────────────────────────────────────────
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc pull

# ── Per-cycle ────────────────────────────────────────────────────────────────
cp /path/to/images/*.jpg data/raw/incoming/
# edit params.yaml (prev/new)
python scripts/01_autolabel.py
labelme data/labeled/labelme_json/needs_review/ --labels configs/autolabel.yaml --autosave
dvc repro
cat runs/evaluate/v1.2.json

# ── Promote ──────────────────────────────────────────────────────────────────
ln -sfn v1.2 models/current
git add params.yaml dvc.lock models/current
git commit -m "promote model v1.2"
git tag -a dataset-v1.2 -m "dataset v1.2" && git tag -a model-v1.2 -m "model v1.2"
dvc push && git push origin main --follow-tags

# ── Inspect ──────────────────────────────────────────────────────────────────
mlflow ui                                           # http://localhost:5000
git tag --list 'model-v*' --sort=-v:refname         # version history
jq '.decision, .delta_mAP50' runs/evaluate/v*.json  # promotion history
ls data/labeled/labelme_json/needs_review/ | wc -l  # review queue depth

# ── Debug ────────────────────────────────────────────────────────────────────
dvc status                                          # which stages need rerun
dvc metrics diff dataset-v1.1 dataset-v1.2         # compare metrics
git checkout dataset-v1.0 && dvc checkout           # reproduce a past version

# ── Rollback ─────────────────────────────────────────────────────────────────
ln -sfn vA.B models/current
git commit -am "rollback to model-vA.B" && git push

# ── Tests ────────────────────────────────────────────────────────────────────
pytest tests/ -v
```

---

<div align="center">

**YOLO Auto-Training Pipeline** — Built for reliability, not just speed.

*When in doubt: read the Hard Rules and ask before making any changes.*

</div>
