# 🐾 Pet Classifier

Classifies **37 cat and dog breeds** from a photo, using transfer learning on a pretrained ResNet18.
The repo covers the full path from data to API: config-driven training, experiment tracking and
model versioning with **MLflow**, evaluation on a held-out test set, promotion of a `@champion`
version, and a **FastAPI** service that ships that exact version in a **Docker** image.

| | |
|---|---|
| **Dataset** | [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/): 7,349 images, 37 breeds (12 cats, 25 dogs) |
| **Model** | ResNet18 (ImageNet weights), new 37-class head |
| **Test accuracy** | **89.7 %** on 3,669 unseen images (frozen backbone baseline) |
| **Stack** | PyTorch · torchvision · MLflow · Pydantic · FastAPI · Docker · uv · pytest · ruff |

---

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Experiment tracking with MLflow](#experiment-tracking-with-mlflow)
- [End-to-end workflow](#end-to-end-workflow)
- [API](#api)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Roadmap](#roadmap)

---

## Results

Baseline run: ResNet18 with a frozen backbone; the best validation epoch was epoch 7.

| Split | Images | Accuracy |
|---|---|---|
| Validation (used to pick the epoch) | 552 | 92.4 % |
| **Test** (evaluated once) | **3,669** | **89.7 %** |

Test accuracy is a little below validation accuracy. That's expected: the validation set was used
to choose the best epoch, so its score is slightly optimistic. The test set was never used for any
decision.

**Hardest and easiest breeds (F1 on test):**

| Hardest | F1 | Easiest | F1 |
|---|---|---|---|
| American Pit Bull Terrier | 0.610 | Keeshond | 0.990 |
| Staffordshire Bull Terrier | 0.622 | Leonberger | 0.990 |
| Ragdoll | 0.716 | Japanese Chin | 0.990 |

The two hardest breeds are both bull-terrier types that look very alike, so they are hard to tell
apart even for people. The confusion matrix shows which breeds get mistaken for which (rows = true
breed, columns = predicted):

<p align="center">
  <img src="reports/confusion_matrix.png" alt="Confusion matrix on the test set" width="600">
</p>

The full per-breed precision, recall and F1 table is in
[`reports/classification_report.txt`](reports/classification_report.txt).

These numbers come from the baseline full training run. The model the API serves is whichever
registered version holds `@champion`; its version and test accuracy are reported by `/health`
(see [API](#api)).

---

## How it works

### Pipeline

```mermaid
flowchart LR
    A[Oxford-IIIT Pet<br/>auto-download] --> B[dataset.py<br/>splits + transforms]
    B --> C[train.py<br/>ResNet18 fine-tuning]
    C -->|params, metrics,<br/>checkpoint, version N| D[(MLflow<br/>runs + registry)]
    D -->|model version N| E[evaluate.py<br/>test set]
    E -->|test_acc, reports| D
    D -->|"@champion"| X[export.py]
    X --> F[models/champion.pt<br/>+ champion.json]
    F --> H[Docker image]
    H --> G[FastAPI app]
```

MLflow sits in the middle: training writes into it, evaluation and export read from it. The API
never talks to MLflow. It only sees the file that `export.py` produced.

### Data splits

The dataset ships with two official splits. The `trainval` split is shuffled with a fixed seed and
divided into train and validation, so every run sees the same split:

```mermaid
flowchart TD
    D[Oxford-IIIT Pet] --> TV["trainval (3,680)"]
    D --> TE["test (3,669)<br/>official split, never shuffled"]
    TV -->|"seeded shuffle (seed=42)"| TR["train (3,128)<br/>augmented"]
    TV --> VA["val (552, 15%)<br/>no augmentation"]
    TR --> U1[learn weights]
    VA --> U2[choose best epoch<br/>compare runs]
    TE --> U3[final score, once]
```

| Split | Transforms | Used for |
|---|---|---|
| Train | Resize 256 → RandomResizedCrop 224 → horizontal flip → colour jitter → normalize | Learning |
| Val / Test | Resize 256 → CenterCrop 224 → normalize | Measuring |

### Model

```mermaid
flowchart LR
    I["Image<br/>3×224×224"] --> R["ResNet18 backbone<br/>ImageNet weights<br/>(frozen by default)"]
    R --> F["512 features"]
    F --> L["New Linear layer<br/>512 → 37<br/>(trained)"]
    L --> O["37 breed scores"]
```

With `freeze_backbone: true`, only the new head is trained (about 19k of 11M parameters). This is
fast and works well because ImageNet features already describe animals well. Set it to `false` to
fine-tune every layer.

### Training loop

Each epoch trains on the train split, then measures the model on validation. The checkpoint
(`output_path`, e.g. `models/best.pt`) is saved **only when validation accuracy beats the best
epoch so far**, so it holds the best epoch rather than the last one.

That local file is a working copy: the next run with the same `output_path` overwrites it. At the
end of the run, a copy is logged to MLflow, where it is kept for good alongside the run's version.

---

## Project structure

```
pet-classifier/
├── app/
│   └── main.py               # FastAPI service: /health, /predict
├── config/
│   ├── config.yaml           # full training run
│   └── debug.yaml            # short smoke test with its own output_path
├── notebooks/
│   ├── eda.ipynb             # dataset exploration
│   └── inference.ipynb       # interactive predictions
├── reports/                  # latest evaluation output
│   ├── classification_report.txt
│   └── confusion_matrix.png
├── src/pet_classifier/
│   ├── config.py             # YAML → validated TrainingConfig (Pydantic)
│   ├── dataset.py            # transforms, splits, DataLoaders
│   ├── model.py              # build ResNet18, rebuild from a checkpoint
│   ├── registry.py           # MLflow conventions; version/alias → run → checkpoint file
│   ├── train.py              # training loop + MLflow logging
│   ├── evaluate.py           # test-set evaluation of a registered model version
│   ├── export.py             # @champion → models/champion.pt + champion.json
│   └── inference.py          # predict one image from the command line
├── tests/                    # pytest: splits, dataloaders, training steps
├── Dockerfile
└── pyproject.toml            # dependencies (managed with uv)
```

Not in git (created locally): `data/` (dataset), `models/` (training checkpoints, plus
`champion.pt`/`champion.json` written by `export.py`), `mlflow.db` and `mlruns/` (MLflow tracking
data).

---

## Quickstart

**Requirements:** Python 3.12+ and [uv](https://docs.astral.sh/uv/). A GPU is optional; training
runs on CPU too, just more slowly.

Run every command from the **repo root**, because the MLflow store path is relative.

```powershell
# 1. Install dependencies
uv sync

# 2. Smoke test: a short run (downloads the dataset on the first run)
uv run python -m pet_classifier.train --config config/debug.yaml

# 3. Full training run
uv run python -m pet_classifier.train --config config/config.yaml

# 4. Browse runs, metrics and models (http://127.0.0.1:5000)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Evaluate a registered model version on the test set (N from the Models page)
uv run python -m pet_classifier.evaluate --model-version N

# 6. Promote it: in the UI, Models → pet-classifier → version N → Aliases → "champion"

# 7. Export the champion to models/champion.pt + models/champion.json
uv run python -m pet_classifier.export

# 8. Predict a single image (uses models/champion.pt)
uv run python -m pet_classifier.inference path/to/image.jpg
```

Example output of step 8 (illustrative):

```
Beagle                         93.1%
Basset Hound                   4.2%
English Cocker Spaniel         1.0%
```

---

## Configuration

Training is driven by a YAML file that is validated by a Pydantic model
([`config.py`](src/pet_classifier/config.py)). Unknown keys and invalid values (e.g. `epochs: 0`)
are rejected before training starts.

| Key | Type | Default (`config.yaml`) | Meaning |
|---|---|---|---|
| `data_dir` | str | `data` | Where the dataset is stored or downloaded |
| `output_path` | str | `models/best.pt` | Where the best checkpoint is written |
| `epochs` | int > 0 | `10` | Training epochs |
| `batch_size` | int > 0 | `32` | Images per batch |
| `lr` | float > 0 | `0.001` | AdamW learning rate |
| `freeze_backbone` | bool | `true` | Train only the new head (`true`) or every layer (`false`) |
| `num_workers` | int ≥ 0 | `2` | DataLoader worker processes |
| `seed` | int | `42` | Seeds weight init, shuffling, augmentation and the train/val split |

**Tip:** create one config file per experiment (e.g. `config/finetune.yaml`). Each run logs its
config file, so you can always see exactly what was tried.

---

## Experiment tracking with MLflow

Every training run is recorded in a local MLflow store: `mlflow.db` (SQLite metadata) and
`mlruns/` (files). No server is needed. Python reads and writes the store directly, and
`mlflow ui` is only a viewer.

### Experiment vs. registered model

Two things share the name `pet-classifier`, and they are different:

```mermaid
flowchart LR
    subgraph EXP["Experiment: pet-classifier (Experiments tab)"]
        R1["run A<br/>FAILED"]
        R2["run B<br/>FINISHED"]
        R3["run C<br/>FINISHED"]
    end
    subgraph REG["Registered model: pet-classifier (Models tab)"]
        V1["version 1"]
        V2["version 2<br/>@champion"]
    end
    R2 -- log_model --> V1
    R3 -- log_model --> V2
```

- **Runs** hold everything about one training execution: params, metric curves, files, and later
  the test score.
- **Versions** are the models themselves, numbered 1, 2, 3… Each one links back to the run that
  produced it. Failed runs don't create a version, so version numbers don't match run order.
- **Aliases** such as `@champion` are movable names that point at exactly one version.

### What gets logged

| When | What | Type |
|---|---|---|
| Start of run | All 8 config values | params |
| Every epoch | `train_loss`, `train_acc`, `val_loss`, `val_acc` (step = epoch) | metrics (curves) |
| End of training | `best_val_acc`, `best_val_loss`, `best_epoch` | metrics |
| End of training | The best checkpoint (under `checkpoint/`) and the config YAML | artifacts |
| End of training | The best model in MLflow format (pickle), registered as a new version of `pet-classifier`, with input/output signature | logged model |
| End of training | `classes.json` (output index → breed name) | artifact |
| `evaluate.py` | `test_acc`, `classification_report.txt`, `confusion_matrix.png`, added to the **training run** of the evaluated version | metrics + artifacts |

The registered model is rebuilt from the **checkpoint**, not taken from memory. After the loop, the
in-memory model holds the *last* epoch's weights, while the checkpoint holds the *best* epoch's.
This keeps `best_val_acc` and the registered model consistent.

### From a version to a file: `registry.py`

A version doesn't hold the checkpoint itself; it points to the run that does. `registry.py` follows
that link, and keeps the storage conventions (registry name, tracking URI, artifact folder) in one
place for `train.py`, `evaluate.py` and `export.py`:

```
"champion" or 2 ──get_model_version()──► version (run_id) ──download_checkpoint()──► local .pt
```

Downstream steps always take the checkpoint from the run's artifacts, never from `models/`, so
they get that version's exact file even after later runs have overwritten the local copy.

### Using a different tracking store

The store defaults to `sqlite:///mlflow.db`. To point at another store, for example a shared MLflow
server, set an environment variable:

```powershell
$env:MLFLOW_TRACKING_URI = "http://my-mlflow-server:5000"
```

### Querying runs from Python

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(
    experiment_names=["pet-classifier"],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.best_val_acc DESC"],
)
runs[
    [
        "run_id",
        "params.lr",
        "params.freeze_backbone",
        "metrics.best_val_acc",
        "metrics.test_acc",
    ]
]
```

---

## End-to-end workflow

```mermaid
flowchart TD
    A[Write a config] --> B[Train]
    B --> C{"Compare runs in MLflow<br/>by best_val_acc"}
    C -->|try something else| A
    C -->|pick a run| D["Find its version N<br/>(Models tab → source run)"]
    D --> E["Evaluate once<br/>evaluate --model-version N"]
    E --> F{test_acc acceptable?}
    F -->|"no: investigate data or bugs,<br/>don't tune on test"| A
    F -->|yes| G["Promote: set @champion<br/>on version N"]
    G --> H["Export<br/>models/champion.pt"]
    H --> I["docker build + run"]
```

1. **Train** one or more configs. Each finished run registers a new version.
2. **Compare** runs in the UI using **validation** results only: sort by `best_val_acc` and overlay
   curves with *Compare* to spot overfitting.
3. **Find the version** of the chosen run: Models → `pet-classifier` → the version whose *source
   run* is the one you picked.
4. **Evaluate it once** on the test set. The results are attached to that run, next to its
   validation metrics.
5. **Promote** it by setting the alias `champion` on that version (Models → version → Aliases).
   Promotion is manual on purpose: training only creates candidates. Setting the alias records the
   decision in `mlflow.db`. It doesn't change a running service until the next deployment.
6. **Export** with `python -m pet_classifier.export`. It resolves `@champion`, refuses versions
   that were never evaluated, downloads that version's checkpoint, checks that it loads, and writes
   `models/champion.pt` plus `models/champion.json` (version, run ID, `test_acc`, `best_val_acc`,
   export time).
7. **Build and run** the Docker image. It contains exactly the exported version.

Export is needed once per release, after moving `@champion`. Training and evaluating don't need it.

> **Why evaluate only once?** Every decision made by looking at a score fits that data a little.
> Validation absorbs those decisions. The test set is valuable because no decision has been based
> on it. Picking models by test score would make it a second validation set.

---

## API

The FastAPI service loads `models/champion.pt` once at startup and keeps it in memory. It needs
neither `mlflow.db` nor `mlruns/` (both are excluded by `.dockerignore`), so the image is
self-contained.

```powershell
# Requires models/champion.pt + champion.json, so run export first
uv run python -m pet_classifier.export

# Run locally
uv run fastapi dev app/main.py

# Or with Docker
docker build -t pet-classifier .
docker run -p 8000:8000 pet-classifier
```

Interactive docs: http://127.0.0.1:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check, plus which model version is being served |
| `POST` | `/predict` | Upload an image (`multipart/form-data`, field `file`) and get the top 3 breeds |

`/health` returns the contents of `champion.json`, so you can tell what a running container serves
without opening MLflow. Example (illustrative):

```json
{
  "status": "ok",
  "model": {
    "model_name": "pet-classifier",
    "alias": "champion",
    "version": 2,
    "run_id": "0778482dc66549459298644da274dd5c",
    "test_acc": 0.882,
    "best_val_acc": 0.899,
    "exported_at": "2026-12-12T02:54:24+00:00"
  }
}
```

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -F "file=@my_dog.jpg"
```

Example response (illustrative):

```json
{
  "filename": "my_dog.jpg",
  "predictions": [
    {"breed": "Beagle", "probability": 0.931},
    {"breed": "Basset Hound", "probability": 0.042},
    {"breed": "English Cocker Spaniel", "probability": 0.010}
  ]
}
```

Files that aren't valid images return `400 Bad Request`. Images in any colour mode (RGBA PNG,
grayscale) are converted to RGB first.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant M as Model (in memory)
    Note over A,M: startup: load champion.pt (model + classes),<br/>champion.json and transforms once
    C->>A: POST /predict (image)
    A->>A: open image, convert to RGB, resize/crop/normalize
    A->>M: forward pass
    M-->>A: 37 scores
    A->>A: softmax → top 3
    A-->>C: JSON: breeds + probabilities
```

---

## Testing

```powershell
uv run pytest          # all tests
uv run ruff check .    # lint
uv run ruff format .   # format
```

| Test file | Covers |
|---|---|
| `test_dataset.py` | Train/val split has no overlap, covers every image, is reproducible; batches have the right shapes |
| `test_train.py` | Evaluation never changes weights; a training step does; invalid `epochs` is rejected |

The training tests use a tiny fake model and random data, so they run in seconds and never create
MLflow runs.

---

## Design decisions

| Decision | Why |
|---|---|
| **Save the best epoch, not the last** | Later epochs can overfit. The checkpoint keeps the epoch with the highest validation accuracy. |
| **Register the model from the checkpoint** | The in-memory model ends on the last epoch. Rebuilding from the checkpoint keeps the registered model and `best_val_acc` consistent. |
| **MLflow calls live in `main()`, plus one line in the training loop** | Run setup belongs at the entry point. Per-epoch metrics only exist inside the loop. The ML functions stay framework-agnostic. |
| **Evaluate a registry version, not a file** | `models/best.pt` is overwritten by every run with the same `output_path`. Evaluating version *N* guarantees the score belongs to the exact model that gets promoted. |
| **Test results go into the training run** | Validation and test results sit side by side, so one page answers "how good is this model and how was it made?" |
| **The registry picks the model; the checkpoint is what ships** | MLflow decides *which* version is the champion. Serving uses the plain checkpoint and `load_checkpoint`, the same loader used everywhere else. |
| **Export at build time, not load from MLflow at startup** | The image contains one known file, so it is reproducible and needs no access to the tracking store. Moving `@champion` never silently changes a running container. Rollback = redeploy the previous image. |
| **Export by alias, evaluate by version** | Evaluation tests a specific candidate; export ships whatever is promoted. The alias stays the single source of truth for production. |
| **Export refuses unevaluated versions** | A version without `test_acc` was never tested, so it can't be shipped by accident. |
| **`registry.py` owns the storage conventions** | Registry name, tracking URI and checkpoint location are written by one script and read by others, so they live in one module instead of being repeated. |
| **Class-order check during evaluation** | The model's labels (from MLflow) and the test labels (from the dataset) come from different sources. A mismatch raises an error instead of producing a wrong report. |
| **Config validated with Pydantic** | Typos and invalid values fail immediately instead of hours into training. |
| **Fixed-seed split** | Every run uses the same train/val split, so runs are comparable. |
| **Frozen BatchNorm when the backbone is frozen** | The backbone runs in eval mode, so its pretrained ImageNet statistics don't drift on a small dataset. |

---

## Roadmap

- [x] **Serve the `@champion` model.** `export.py` resolves `@champion` to `models/champion.pt`
      before `docker build`, so each image contains exactly one known model version.
- [x] **One home for MLflow settings.** `registry.py` holds the tracking URI, registry name and
      checkpoint location.
- [ ] **One loading path.** `evaluate.py` still loads the MLflow-format model; switch it to
      `download_checkpoint` + `load_checkpoint`, so it tests exactly the file that ships.
- [ ] **Keep MLflow out of the API process.** `app/main.py` imports `get_device` from `train.py`,
      which pulls in MLflow. Move `get_device` to `model.py`.
- [ ] **Stop debug runs registering versions.** Add a `register_model` config flag (`false` in
      `debug.yaml`).
- [ ] **One-command release:** chain export and `docker build` (a script, Makefile target, or CI
      job).
- [ ] **Experiments:** full fine-tuning (`freeze_backbone: false`) with a lower learning rate,
      longer training, and a stronger backbone.
- [ ] **CI:** run `pytest` and `ruff` on every push.
