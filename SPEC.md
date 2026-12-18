# Road Segmentation (BDD100K, YOLO-seg) — Master Spec

**Goal:** a trained, evaluated, exportable road-segmentation model (YOLO-seg, single class `road`) on BDD100K, with a reproducible pipeline, a short demo and a report.

This file is the single source of truth. Work the steps in order. A step is finished only when every **Done when** check under it is ticked. Tick boxes in the PR that finishes the step.

Legend: `[x]` done and verified · `[ ]` to do.

**Detailed per-feature specs** (design, tasks, acceptance, risks) are kept **locally** in `.claude/specs/` (git-ignored, not on GitHub): `01-validate-dataset` … `08-package-report`, plus a `README.md` index.

---

## 1. Working agreement

### Where things run
| Work | Where | Why |
|---|---|---|
| Dataset validation, dataloader visualization | **Local (VS Code, CPU)** using `.venv` | No GPU needed; data is in `data/road_dataset/` |
| Training smoke test (1 epoch, tiny imgsz, few images) | **Local (CPU)** | Catch bugs before spending Kaggle quota |
| Real training, long runs | **Kaggle GPU** | No local GPU |
| Evaluation code | **`cv-toolkit`** (separate GitHub repo) | Reusable library; this repo only calls it |

### Rules
1. **Sample first:** prototype in `notebooks/check.ipynb` on `data/sample/`, then move working code into `src/`.
2. **Logic in `src/`.** Notebooks import from `src/`. Only batch / long-running work gets a script in `scripts/`.
3. **Config-driven paths.** Every script/notebook reads paths from a YAML in `config/`, so the same code runs locally and on Kaggle (`/kaggle/input`, `/kaggle/working`).
4. **Kaggle pulls from GitHub.** The Kaggle notebook starts with `git clone`. Code must be pushed (and merged, or branch checked out) first.
5. **One branch per feature:** `feat/<name>` → commit → push → PR (browser) → merge → delete branch (remote + local) → `git checkout main && git pull`.
6. **No co-author / Claude attribution line** in commits or PR descriptions.
7. **cv-toolkit changes** follow the same branch → PR → delete flow in that repo; Kaggle installs it with `pip install git+https://github.com/<you>/cv-toolkit`.
8. Nothing trains before Step 2 passes and the local smoke test (Step 3) passes.
9. One change per experiment; log every run in the results table.

### Per-feature loop
branch → test on samples in `check.ipynb` → module in `src/` → notebook/script → push → PR → merge → delete branch → (Kaggle run if GPU needed).

---

## 2. Folder structure

Legend: ✅ exists now · 🆕 to be created

```
RoadSegmentation_Seg/
├── SPEC.md                          ✅ this file (replaces ROADMAP.md)
├── README.md                        🆕 Step 8
├── requirements.txt                 ✅ core deps (no torch; Kaggle has its own)
├── requirements-dev.txt             ✅ + jupyter/ipykernel for local notebooks
├── requirements-export.txt          🆕 Step 7: onnx, onnxruntime
├── .gitignore                       ✅
├── config/
│   ├── sample.yaml                  ✅ local sample (data/sample -> runs/sample_yolo_out)
│   ├── kaggle.yaml                  ✅ Kaggle paths for raw -> YOLO conversion
│   ├── local_dataset.yaml           🆕 Step 1 (+ dataloader block in Step 2)
│   ├── train.yaml                   ✅ Step 3: model / imgsz / epochs / batch / seed
│   ├── train_smoke.yaml             ✅ Step 3: tiny CPU config
│   ├── train_kaggle.yaml            ✅ Step 4: Kaggle paths
│   ├── predict.yaml                 🆕 Step 7
│   └── experiments/                 🆕 Step 6: one small yaml per experiment
├── src/
│   ├── __init__.py                  ✅
│   ├── mask_to_yolo.py              ✅ mask -> YOLO polygons, convert_split, write_dataset_yaml
│   ├── visualize_loader.py          ✅ create_segment_dataloader, render_batch_overlays
│   ├── validate_dataset.py          🆕 Step 1
│   ├── dataloader_checks.py         ✅ Step 2
│   ├── train_utils.py               ✅ Step 3
│   └── infer_utils.py               🆕 Step 7
├── scripts/
│   ├── prepare_dataset.py           ✅ keep: re-run conversion (e.g. full dataset)
│   ├── train.py                     ✅ Step 3
│   ├── predict.py                   🆕 Step 7
│   └── export_onnx.py               🆕 Step 7 (or a mode of predict.py)
├── notebooks/
│   ├── check.ipynb                  ✅ sample playground (clear outputs, ~4 MB)
│   ├── 01_validate_dataset.ipynb    🆕 Step 1
│   ├── 02_visualize_dataloader.ipynb ✅ Step 2
│   ├── 03_train_kaggle.ipynb        ✅ Step 4
│   └── 04_evaluate_kaggle.ipynb     🆕 Step 5
├── .claude/specs/                   ✅ per-feature specs (local only, git-ignored)
├── docs/REPORT.md                   🆕 Step 8
├── assets/model_architecture.png    ✅
└── data/ runs/ .venv/ *.pt          ✅ git-ignored, local only
```

**Local data (git-ignored)**
- `data/road_dataset/` — validated YOLO-seg dataset (7000 train / 1000 val; full BDD100K seg split)
- `data/sample/` — 5 train + 5 val raw images with masks, for sample tests
- `.venv/` — Python 3.11, CPU `torch` 2.16, `ultralytics` 8.4, `opencv`, Jupyter; notebook kernel **"Python (road-seg .venv)"**

---

## 3. Dataset facts (verified)

`data/road_dataset/` is the YOLO-seg conversion of BDD100K road masks made by `src/mask_to_yolo.py` on Kaggle.

- 7000 train + 1000 val images; one label file per image; no orphan images or labels.
- Every label line is class `0`; every polygon has ≥ 3 points; all coordinates lie in [0, 1].
- 184 train + 12 val images (≈ 2.4%) have **empty labels** (no road). Valid background images.
- ≈ 2.5 polygons per image; many are small fragments (road split by cars; `RETR_EXTERNAL`). Not an error. Revisit `min_area_px` (default 25) / `approx_epsilon_ratio` (0.001) if mask IoU suffers.
- Overlays on 4 images (city, highway, rain, night) looked correct.
- `dataset.yaml` has `path: .` — resolve to an absolute path (or run from the dataset dir).
- Kaggle input is read-only → Ultralytics cannot write `labels/*.cache` there (warning only); copy to `/kaggle/working` if it causes trouble.
- 7000 train / 1000 val matches the **complete official BDD100K segmentation train/val split** (verify against the BDD100K docs). There is no larger segmentation-mask set to convert; more data would mean a different label type (e.g. drivable-area), i.e. a different task.
- The official val set is used for model selection *and* reporting unless a held-out policy is adopted (open question in local spec `06-improve`).

---

## 4. Steps and "Done when" checks

### Step 0 — Environment & cleanup — ✅ DONE (PR #1, PR #2)
**Done when:**
- [x] Configs live in `config/` (`sample.yaml`, `kaggle.yaml`); stale `sample_test.yaml` removed
- [x] Script defaults and `check.ipynb` point at `config/sample.yaml`
- [x] Junk deleted (partial download, zip, `__pycache__`, `*.cache`, `runs/` sample outputs)
- [x] `.gitignore` covers local settings, caches, zips, `.venv/`
- [x] `.venv` created; `torch`, `ultralytics`, `cv2`, Jupyter import without errors; `src.visualize_loader` imports
- [x] Notebook kernel registered ("Python (road-seg .venv)")
- [x] `requirements.txt` + `requirements-dev.txt` committed to `main`
- [x] Branches merged and deleted; `main` clean

### Step 1 — Notebook 01: validate the converted dataset (local) — branch `feat/validate-dataset`
Build `src/validate_dataset.py`, `config/local_dataset.yaml`, `notebooks/01_validate_dataset.ipynb`.

**Done when:**
- [x] `config/local_dataset.yaml` points at `data/road_dataset`
- [x] `src/validate_dataset.py` checks: image↔label pairing, class IDs, coordinate range, ≥ 3 points, empty-label count, polygons per image, polygon-area stats
- [x] Notebook runs top to bottom in `.venv` with **zero** format errors and reproduces §3: 7000/1000 images, 184/12 empty labels
- [x] Notebook shows random overlays plus extreme cases (largest/smallest polygons, empty-label images)
- [ ] You have eyeballed the overlays and they look right
- [x] Notebook outputs are small (no multi-MB embedded outputs)
- [ ] PR merged, branch deleted

### Step 2 — Notebook 02: visualize the dataloader (local, CPU) — branch `feat/dataloader-notebook`
Gate before any training.

**Done when:**
- [x] `notebooks/02_visualize_dataloader.ipynb` uses `src/visualize_loader.py` on `data/road_dataset` (`workers=0`, batch ≈ 5)
- [x] Un-augmented val batches: masks align with the road after letterbox/resize
- [x] Augmented train batches (mosaic, HSV, flip, scale): masks still align with the road
- [x] Batch tensors are `(B, 3, 640, 640)`; every `cls` value is `0`
- [x] Empty-label images load without errors
- [x] `dataset.yaml` path behaviour documented: works for our helper; Ultralytics needs an absolute path (fix in Step 3)
- [x] Any misalignment found is fixed in `src/` and re-checked
- [x] `scripts/inspect_dataloader.py` deleted
- [ ] PR merged, branch deleted

### Step 3 — Training pipeline + local smoke test — branch `feat/train-baseline`
**Done when:**
- [x] Dataset path handled: `dataset.yaml` has `path: .`, which Ultralytics resolves against the cwd (breaks `model.train` from repo root) — pass/write an absolute path (found in Step 2)
- [x] `config/train.yaml` exists, default dataset `data/road_dataset_clean` (model `yolo11n-seg`, imgsz 640, epochs 50, batch, seed, project/name)
- [x] `scripts/train.py` reads the YAML, trains with Ultralytics, saves `best.pt` + `results.csv`
- [x] Local CPU smoke test passes: 1 epoch, imgsz ≈ 320, ≈ 20 images, train + val + save all succeed
- [x] Same script works with Kaggle paths via config (no hard-coded paths)
- [ ] PR merged, branch deleted

### Step 4 — Baseline on Kaggle — branch `feat/kaggle-notebook`
**Done when:**
- [x] `data/road_dataset_clean` (6733 train / 989 val) available on Kaggle (uploaded dataset or existing output); read-only cache issue handled
- [x] `notebooks/03_train_kaggle.ipynb`: `git clone` → `pip install -r requirements.txt` → smoke run (1–2 epochs, ≈ 500 images) passes
- [x] Full baseline trained: `yolo11s-seg`, imgsz 640, ≈ 50 epochs
- [x] `best.pt` and `results.csv` downloaded and kept (git-ignored)
- [x] Baseline row filled in the results table (§6): mask mAP50, mAP50-95, precision, recall
- [ ] PR merged, branch deleted

### Step 5 — Evaluation & error analysis (in `cv-toolkit`)
**Done when:**
- [ ] Per-image road IoU / Dice implemented in `cv-toolkit` (own branch → PR → delete there)
- [ ] Called from the Kaggle notebook; overall IoU/Dice recorded in the results table
- [ ] Breakdown by condition: day/night, clear/rain/snow, highway/city
- [ ] 20 worst predictions collected and failure modes categorized (shadows, wet road, occlusion, lane markings, polygon simplification) with example images
- [ ] Checked whether `approx_epsilon_ratio` / `min_area_px` hurt quality

### Step 6 — Improve (time-boxed ≈ 1–2 days)
One change per run, in this order; log each in §6.

**Done when:**
- [ ] Larger model (`s` → `m`) / longer training tried
- [ ] Higher resolution tried (imgsz 800/960; BDD is 1280×720)
- [ ] Augmentation tuning tried (HSV for night, mosaic off in last epochs)
- [ ] Label fixes from Step 5 applied (epsilon, min area, polygon merging) if warranted
- [ ] Held-out policy decided (see local spec `06-improve`)
- [ ] Best model chosen with a clear comparison table
- [ ] Stop rule: halt after two experiments that each give < 1% IoU gain

### Step 7 — Export & inference
**Done when:**
- [ ] `scripts/predict.py` handles image / folder / video → mask overlay
- [ ] ONNX export done; outputs match PyTorch within tolerance
- [ ] FPS / ms per frame measured and recorded
- [ ] A sample video in → overlay video out works

### Step 8 — Package & report
**Done when:**
- [ ] `README.md`: problem, data, pipeline diagram, reproduce steps, results
- [ ] 3–5 qualitative result images + short video/GIF
- [ ] Final report: baseline vs improved, error analysis, limitations, future work
- [ ] A fresh clone can reproduce the numbers by following the README
- [ ] Release tagged `v1.0`

---

## 5. Status

| Step | Status |
|---|---|
| 0 Environment & cleanup | ✅ done |
| 1 Validate dataset notebook | ✅done |
| 2 Visualize dataloader notebook | 🟡 done locally, PR pending |
| 3 Training pipeline + local smoke | 🟡 done locally, PR pending |
| 4 Kaggle baseline | 🟡 done on Kaggle, PR pending |
| 5 Evaluation (cv-toolkit) | ☐ |
| 6 Improve | ☐ |
| 7 Export & inference | ☐ |
| 8 Package & report | ☐ |

Already true before Step 1: mask→YOLO conversion (`src/mask_to_yolo.py`), prep script, dataloader helper (`src/visualize_loader.py`), and a converted dataset that has been spot-validated (§3). Step 1 turns that spot-check into a repeatable notebook.

## 6. Results table (fill as you go)

| Run | Model | imgsz | Epochs | Change vs previous | Mask mAP50 | mAP50-95 | Precision | Recall | Road IoU | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | yolo11s-seg | 640 | 50 | — | 0.600 | 0.460 | 0.842 | 0.508 | | Kaggle T4, 95 min, commit 8380861, best ep 48, plateauing (+0.006 mAP50-95 over last 10 ep); road_dataset_clean 6733/989 |

## 7. Schedule (fastest path ≈ 5–6 days)

| Day | Steps |
|---|---|
| 1 | 0 ✅, 1, 2 |
| 2 | 3, 4 |
| 3 | 5 |
| 4–5 | 6 |
| 6 | 7, 8 |
