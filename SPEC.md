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
10. **Three splits, three jobs.** `train` fits the model, `val` selects checkpoints during training, `test` is used for inference and the model comparison (Step 7) and then the final cv-toolkit evaluation of the chosen model (Step 8). No training or tuning decision may look at `test`.

### Per-feature loop
branch → test on samples in `check.ipynb` → module in `src/` → notebook/script → push → PR → merge → delete branch → (Kaggle run if GPU needed).

---

## 2. Folder structure

Legend: ✅ exists now · 🆕 to be created

```
RoadSegmentation_Seg/
├── SPEC.md                          ✅ this file (replaces ROADMAP.md)
├── README.md                        🆕 Step 11
├── requirements.txt                 ✅ core deps (no torch; Kaggle has its own)
├── requirements-dev.txt             ✅ + jupyter/ipykernel for local notebooks
├── requirements-export.txt          🆕 Step 10: onnx, onnxruntime
├── .gitignore                       ✅
├── config/
│   ├── sample.yaml                  ✅ local sample (data/sample -> runs/sample_yolo_out)
│   ├── kaggle.yaml                  ✅ Kaggle paths for raw -> YOLO conversion
│   ├── local_dataset.yaml           🆕 Step 1 (+ dataloader block in Step 2)
│   ├── train.yaml                   ✅ Step 3: model / imgsz / epochs / batch / seed
│   ├── train_smoke.yaml             ✅ Step 3: tiny CPU config
│   ├── train_kaggle.yaml            ✅ Step 4 (data path -> new split in Step 6)
│   ├── train_kaggle_l.yaml          🆕 Step 6: yolo11l-seg, extends train_kaggle.yaml
│   ├── split.yaml                   ✅ Step 5: ratios 80/10/10, seed, group-by-video
│   ├── eval.yaml                    🆕 Step 7: weights, split, conf, output dir
│   ├── predict.yaml                 🆕 Step 10
│   └── experiments/                 🆕 Step 9: one small yaml per experiment
├── src/
│   ├── __init__.py                  ✅
│   ├── mask_to_yolo.py              ✅ mask -> YOLO polygons, convert_split, write_dataset_yaml
│   ├── visualize_loader.py          ✅ create_segment_dataloader, render_batch_overlays
│   ├── validate_dataset.py          🆕 Step 1
│   ├── dataloader_checks.py         ✅ Step 2
│   ├── train_utils.py               ✅ Step 3
│   ├── split_dataset.py             ✅ Step 5: group-by-video split, manifest, checks
│   ├── eval_utils.py                🆕 Step 7: YOLO labels / model output -> cv-toolkit jsons
│   └── infer_utils.py               🆕 Step 10
├── scripts/
│   ├── prepare_dataset.py           ✅ keep: re-run conversion (e.g. full dataset)
│   ├── train.py                     ✅ Step 3
│   ├── make_split.py                ✅ Step 5: build data/road_dataset_split
│   ├── infer_to_json.py             🆕 Step 7/8: model inference over a split -> pred jsons (+ gt jsons) for the evaluator
│   ├── predict.py                   🆕 Step 10: demo inference (image / folder / video -> overlay)
│   └── export_onnx.py               🆕 Step 10 (or a mode of predict.py)
├── notebooks/
│   ├── check.ipynb                  ✅ sample playground (clear outputs, ~4 MB)
│   ├── 01_validate_dataset.ipynb    🆕 Step 1
│   ├── 02_visualize_dataloader.ipynb ✅ Step 2
│   ├── 03_train_kaggle.ipynb        ✅ Step 4 (also runs Step 6: base-s and L)
│   ├── 04_compare_models.ipynb      🆕 Step 7: s vs L on test, precision / recall
│   └── 05_evaluate_final.ipynb      🆕 Step 8: cv-toolkit evaluation of the selected model on test, error analysis
├── .claude/specs/                   ✅ per-feature specs (local only, git-ignored)
├── docs/REPORT.md                   🆕 Step 11
├── assets/model_architecture.png    ✅
└── data/ runs/ .venv/ *.pt          ✅ git-ignored, local only
```

**Local data (git-ignored)**
- `data/road_dataset/` — validated YOLO-seg dataset (7000 train / 1000 val; full BDD100K seg split)
- `data/road_dataset_clean/` — label-reviewed subset (6733 train / 989 val); source for the new split
- `data/road_dataset_split/` — ✅ Step 5: train / val / test (80/10/10, grouped by video); used from Step 6 on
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
- `road_dataset_clean` = `road_dataset` minus the images dropped in label review (`config/label_fixes.yaml`): 6733 train + 989 val.
- Filenames are `<video id>-<frame id>`. The 6733 train images come from 5864 videos, 718 frames come from long videos with many frames (up to 179 per video in train, 203 in val), and **32 videos already appear in both official train and val** (mild leakage in the official split).
- **New split (Step 5, built):** 7722 images from 6531 videos → train 6176 / val 773 / test 773 (6178 / 772 / 772 targeted), no video in two splits, identical on rebuild (seed 0). Empty-label images: 83 / 5 / 13. `data/road_dataset_split/splits.json` records stem → split and the original split of each image.
- **Decision:** the official val set must not be both the selection set and the final report set. Step 5 builds a new train / val / test split (80/10/10) from the 7722 clean images, keeping every video inside one split. All results from Step 6 on use it. The first baseline (Step 4) was trained on the old split, so it is a provisional reference only.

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
- [x] PR merged, branch deleted

### Step 3 — Training pipeline + local smoke test — branch `feat/train-baseline`
**Done when:**
- [x] Dataset path handled: `dataset.yaml` has `path: .`, which Ultralytics resolves against the cwd (breaks `model.train` from repo root) — pass/write an absolute path (found in Step 2)
- [x] `config/train.yaml` exists, default dataset `data/road_dataset_clean` (model `yolo11n-seg`, imgsz 640, epochs 50, batch, seed, project/name)
- [x] `scripts/train.py` reads the YAML, trains with Ultralytics, saves `best.pt` + `results.csv`
- [x] Local CPU smoke test passes: 1 epoch, imgsz ≈ 320, ≈ 20 images, train + val + save all succeed
- [x] Same script works with Kaggle paths via config (no hard-coded paths)
- [x] PR merged, branch deleted

### Step 4 — Baseline on Kaggle — branch `feat/kaggle-notebook` — ✅ DONE (PR #9)
Provisional baseline on the **old** official split. Numbers are kept in §6 as `v0`; they are not comparable with later rows because the data split changes in Step 5.

**Done when:**
- [x] `data/road_dataset_clean` (6733 train / 989 val) available on Kaggle (uploaded dataset or existing output); read-only cache issue handled
- [x] `notebooks/03_train_kaggle.ipynb`: `git clone` → `pip install -r requirements.txt` → smoke run (1–2 epochs, ≈ 500 images) passes
- [x] Full baseline trained: `yolo11s-seg`, imgsz 640, ≈ 50 epochs
- [x] `best.pt` and `results.csv` downloaded and kept (git-ignored)
- [x] Baseline row filled in the results table (§6): mask mAP50, mAP50-95, precision, recall
- [x] PR merged, branch deleted

### Step 5 — New dataset split: train / val / test (local) — branch `feat/dataset-split`
Build `src/split_dataset.py`, `scripts/make_split.py`, `config/split.yaml` → `data/road_dataset_split/`.
Pool the 7722 images of `road_dataset_clean` (old train + old val), group by video id (filename prefix before the first `-`), and assign whole groups to train / val / test ≈ 80 / 10 / 10 by image count with a fixed seed.

**Done when:**
- [x] `config/split.yaml` holds ratios, seed and the grouping rule
- [x] Counts 6176 train / 773 val / 773 test (targets 6178 / 772 / 772); every image has a label file, no orphans
- [x] No video id and no image stem appears in more than one split (checked by code, not by eye)
- [x] Empty-label images appear in every split (83 / 5 / 13 in train / val / test); mean brightness per split reported (112.7 / 123.9 / 115.2 on a 300-image sample; val is slightly brighter)
- [x] `dataset.yaml` lists train / val / test; `src/validate_dataset.py` reports zero format errors on the new folder
- [x] A few overlays per split eyeballed
- [x] Split manifest (`splits.json`: stem → split) written next to the data; `road_dataset_clean` left untouched
- [ ] New dataset uploaded to Kaggle as a private dataset
- [ ] PR merged, branch deleted

### Step 6 — Retrain the base model and train yolo11l-seg on the new split (Kaggle) — branch `feat/train-compare-models`
Same settings for both runs (imgsz 640, 50 epochs, seed 0, batch 16), so model size is the only difference. If L runs out of GPU memory, lower `batch` for L only and record it.

**Done when:**
- [x] `config/train_kaggle.yaml` points at the new split; `config/train_kaggle_l.yaml` extends it with `yolo11l-seg.pt` and `name: large`
- [ ] Kaggle smoke run (≈ 500 images, 2 epochs) passes for L
- [x] Base `yolo11s-seg` retrained on the new train split
- [x] `yolo11l-seg` trained on the new train split
- [x] `best.pt` + `results.csv` + `run_summary.json` of both runs downloaded and kept (git-ignored, `runs/base_s`, `runs/large`)
- [x] Both rows filled in §6 (Ultralytics mask metrics on **val**, training time, weight size)
- [ ] PR merged, branch deleted

### Step 7 — Run both models over test, then compare them — branches `feat/compare-models` + cv-toolkit `feat/segmentation-eval`
Run both models over the **test** split with `scripts/infer_to_json.py` (the *evaluation* inference: it only writes `pred/*.json` and `gt/*.json`, no drawing), then compare the two models on **precision and recall** and choose the one to carry forward. The full cv-toolkit evaluation (IoU / Dice, error analysis) is Step 8. Not to be confused with Step 10, the *demo* inference (`predict.py`: overlays, video, ONNX, FPS).

**Done when:**
- [ ] cv-toolkit `SegImageEvaluator` / `SegDatasetEvaluator` merged (own branch → PR → delete there)
- [ ] `scripts/infer_to_json.py` runs a model over a split and writes `pred/*.json` (and `gt/*.json`) in the cv-toolkit format (CPU or Kaggle)
- [ ] The script is run once per model on test, same settings (conf 0.001), one output folder per model
- [ ] `notebooks/04_compare_models.ipynb` shows one table, compared mainly on precision and recall (plus mask mAP50 / mAP50-95, parameters, ms per image, weight size)
- [ ] Per-image paired comparison (where L wins / loses) and a small gallery of disagreements
- [ ] Final model chosen by you from the table; the reason is written in §6
- [ ] §6 / report states that the model was selected on `test`, so the Step 8 numbers are slightly optimistic
- [ ] PR merged, branch deleted

### Step 8 — Evaluation & error analysis of the selected model on the test set (in `cv-toolkit`) — branch `feat/evaluate-final`
Evaluate the model chosen in Step 7 on `test` with the cv-toolkit evaluator, using the pred/gt jsons already written by `scripts/infer_to_json.py`. Metric code comes from the cv-toolkit work in Step 7.

**Done when:**
- [ ] Per-image road IoU / Dice on the test set; overall numbers recorded in §6 (test row)
- [ ] Breakdown by condition: brightness proxy (day / night), plus weather / scene / time-of-day if the BDD100K labels json is available
- [ ] 20 worst predictions collected and failure modes categorized (shadows, wet road, occlusion, parking lots / near-field label ambiguity, lane markings, polygon simplification) with example images
- [ ] Checked whether `approx_epsilon_ratio` / `min_area_px` hurt quality (label ceiling)
- [ ] PR merged, branch deleted

### Step 9 — Improve (time-boxed ≈ 1–2 days)
One change per run, in this order; log each in §6. Tuning decisions use `val` only.

**Done when:**
- [ ] Longer training tried (model size is already compared in Steps 6–7)
- [ ] Higher resolution tried (imgsz 800/960; BDD is 1280×720)
- [ ] Augmentation tuning tried (HSV for night, mosaic off in last epochs)
- [ ] Label fixes from Step 8 applied (epsilon, min area, polygon merging) if warranted
- [x] Held-out policy decided: three-way split from Step 5, `test` used only in Step 8
- [ ] Best model chosen with a clear comparison table
- [ ] Stop rule: halt after two experiments that each give < 1% IoU gain

### Step 10 — Demo inference & export (`predict.py`, ONNX, speed)
This is the inference for *using* the model (overlays on images / video). It is separate from `infer_to_json.py`, which only feeds the evaluator.

**Done when:**
- [ ] `scripts/predict.py` handles image / folder / video → mask overlay
- [ ] ONNX export done; outputs match PyTorch within tolerance
- [ ] FPS / ms per frame measured and recorded
- [ ] A sample video in → overlay video out works

### Step 11 — Package & report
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
| 1 Validate dataset notebook | ✅ done |
| 2 Visualize dataloader notebook | ✅ done (PR #7) |
| 3 Training pipeline + local smoke | ✅ done (PR #8) |
| 4 Kaggle baseline (old split, provisional) | ✅ done (PR #9) |
| 5 New split train / val / test | 🟡 built and checked locally; Kaggle upload + PR pending |
| 6 Retrain base + train yolo11l-seg (Kaggle) | 🟡 both runs done, results in §6; PR pending |
| 7 Inference on both + comparison (test) | 🟡 evaluator written in cv-toolkit (uncommitted, tested on synthetic data); export script drafted |
| 8 Evaluate selected model on test | ☐ |
| 9 Improve | ☐ |
| 10 Export & inference | ☐ |
| 11 Package & report | ☐ |

Already true before Step 1: mask→YOLO conversion (`src/mask_to_yolo.py`), prep script, dataloader helper (`src/visualize_loader.py`), and a converted dataset that has been spot-validated (§3).

## 6. Results table (fill as you go)

Metrics are Ultralytics mask metrics on the `val` split (the Step 7 comparison on `test` is noted in Notes) of the dataset named in Notes, unless the Run name says otherwise. Road IoU comes from the cv-toolkit evaluator (mean per-image IoU over images that contain road).

| Run | Model | imgsz | Epochs | Change vs previous | Mask mAP50 | mAP50-95 | Precision | Recall | Road IoU | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| v0 baseline (old split) | yolo11s-seg | 640 | 50 | — | 0.600 | 0.460 | 0.842 | 0.508 | 0.909 | Kaggle T4, 95 min, commit 8380861, best ep 48, plateauing; road_dataset_clean 6733/989 (old official split); pooled IoU 0.917; provisional, not comparable with rows below |
| base-s (new split) | yolo11s-seg | 640 | 50 | new split | 0.581 | 0.433 | 0.816 | 0.511 | | Step 6; Kaggle, 87 min, commit 4b39fb2, best ep 40; best.pt 20 MB; road IoU comes in Step 7/8 |
| large (new split) | yolo11l-seg | 640 | 50 | model size s → l | 0.600 | 0.448 | 0.823 | 0.512 | | Step 6; Kaggle, 238 min, commit 4b39fb2, best ep 40; best.pt 56 MB; road IoU comes in Step 7/8 |
| base-s merged labels | yolo11s-seg | 640 | 50 | labels: fragments merged to 1 polygon/image (`road_dataset_merged`, min piece 0.2%) | 0.971 | 0.813 | 0.962 | 0.963 | 0.907 (test, pooled) | Step 9a; Kaggle, 90 min, commit a1c6628. Test (merged GT, conf 0.25): pooled IoU 0.907 / Dice 0.951, instance P 0.930 / R 0.986, mAP50 0.987. Pixel IoU is unchanged vs fragment-trained models (0.908-0.910): only instance metrics improved. Merged raster vs original pieces IoU 0.996 |
| final model on test | | | | | | | | | | Step 8, evaluated once |

## 7. Schedule (rough, GPU time dominates)

| Day | Steps |
|---|---|
| 1 | 0 ✅, 1 ✅, 2 ✅ |
| 2 | 3 ✅, 4 ✅ |
| 3 | 5 (split, upload to Kaggle) |
| 4 | 6 (two Kaggle runs: base-s ≈ 1.5 h, L ≈ 6 h; start both in separate sessions and wait) |
| 5 | 7 (inference + comparison, choose model) |
| 6 | 8 (test-set evaluation and error analysis) |
| 7–8 | 9 |
| 9 | 10, 11 |
