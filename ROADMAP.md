# Road Segmentation (BDD100K, YOLO-seg) — Roadmap

Goal: a trained, evaluated, exportable road-segmentation model (YOLO-seg, single class `road`) on BDD100K, with a reproducible pipeline and a short demo/report.

Tick boxes as you go. Do the steps in order; each has a "Done when" check.

---

## 1. Working agreement (applies to every feature)

**Where things run**

| Work | Where | Why |
|---|---|---|
| Dataset validation, dataloader visualization | **Local (VS Code, CPU)** | No GPU needed; data is already in `data/road_dataset/` |
| Smoke test of training (1 epoch, tiny imgsz, few images) | **Local (CPU)** | Catch bugs before spending Kaggle quota |
| Real training, long runs | **Kaggle GPU** | No local GPU |
| Evaluation code | **`cv-toolkit`** (separate GitHub repo) | Reusable library; this repo only calls it |

**Rules**
- **Sample first:** prototype in `notebooks/check.ipynb` on the sample images, then move working code into `src/`.
- **Logic in `src/`, thin entry points elsewhere:** notebooks import from `src/`; only batch / long-running work gets a script in `scripts/`.
- **Config-driven paths:** every script/notebook reads paths from a YAML in `config/`, so the same code runs locally and on Kaggle (`/kaggle/input`, `/kaggle/working`).
- **Kaggle pulls from GitHub:** the Kaggle notebook starts with `git clone <repo>` (optionally checkout a branch to test). Code must be pushed first.
- **One branch per feature:** `git checkout -b feat/<name>` → commit → push → PR → merge → delete branch (local + remote) → `git checkout main && git pull`.
- **cv-toolkit changes** follow the same branch → PR → delete flow in that repo; Kaggle installs it with `pip install git+https://github.com/<you>/cv-toolkit`.

**Per-feature loop:** branch → test on samples in `check.ipynb` → write module in `src/` → (notebook/script) → push + PR → run on Kaggle via clone if GPU needed → merge → delete branch.

---

## 2. Target folder structure
```
RoadSegmentation_Seg/
├── README.md
├── ROADMAP.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── sample.yaml              # local sample data (replaces config_sample.yaml / sample_test.yaml)
│   ├── local_dataset.yaml       # points at data/road_dataset (validation + dataloader notebooks)
│   ├── kaggle.yaml              # Kaggle paths (replaces notebooks/config.yaml)
│   └── train.yaml               # model / imgsz / epochs / batch / seed
├── src/
│   ├── __init__.py
│   ├── mask_to_yolo.py          # existing: mask -> YOLO polygons
│   ├── visualize_loader.py      # existing: dataloader + overlays
│   ├── validate_dataset.py      # NEW: pairing, format, empties, stats, overlays
│   └── train_utils.py           # later, only if train.py needs shared helpers
├── scripts/
│   ├── prepare_dataset.py       # keep: re-run conversion (e.g. full dataset)
│   ├── train.py                 # NEW (Phase 2): reproducible training from YAML
│   └── predict.py               # NEW (Phase 5): image/video -> overlay
├── notebooks/
│   ├── check.ipynb              # sample-image testing playground
│   ├── 01_validate_dataset.ipynb        # NEW: is the converted dataset correct?
│   ├── 02_visualize_dataloader.ipynb    # NEW: does training see correct data?
│   └── 03_train_kaggle.ipynb            # NEW: clone -> train -> evaluate (cv-toolkit)
├── assets/
│   └── model_architecture.png
└── (git-ignored, local only) data/  runs/  .venv/  *.pt
```

---

## 3. Keep / move / delete (current folder)

**Keep**
- `src/mask_to_yolo.py`, `src/visualize_loader.py`, `src/__init__.py` — real logic
- `scripts/prepare_dataset.py` — re-runnable batch conversion
- `notebooks/check.ipynb` (clear outputs before committing — it's ~4 MB)
- `assets/model_architecture.png`
- `data/road_dataset/` — **the validated 8k YOLO-seg dataset (7000 train / 1000 val)**
- `data/sample/` — 2 raw images + masks for sample tests
- `runs/` — empty, git-ignored output folder (recreated by scripts)
- `.claude/specs/` — if you use it

**Move / rename**
- `config_sample.yaml` (root) → `config/sample.yaml`
- `notebooks/config.yaml` (Kaggle paths) → `config/kaggle.yaml`
- `config/sample_test.yaml` — stays deleted (` D` in git); `config/sample.yaml` replaces it
- Script default `ROOT/config.yaml` doesn't exist → default to `config/sample.yaml`

**Delete**
- `data/Unconfirmed 711300.crdownload` — partial download
- `data/road_dataset.zip` — already extracted (~1 GB)
- `src/__pycache__/` — generated
- `scripts/inspect_dataloader.py` — **after** `02_visualize_dataloader.ipynb` replaces it

**Add**
- `README.md`, `requirements.txt`
- `.gitignore` entries: `.claude/settings.local.json`, `*.cache`, `*.crdownload`, `*.zip`, `.venv/`

---

## 4. Dataset facts (validated)
- `data/road_dataset/`: 7000 train + 1000 val images, one label per image, no orphans, no bad class IDs, all coords within [0, 1], all polygons ≥ 3 points.
- 184 train + 12 val images (~2.4%) have empty labels (no road) — valid background images.
- ~2.5 polygons per image; many small fragments (road split by cars, `RETR_EXTERNAL`). Not an error; revisit `min_area_px` if mask IoU suffers (Phase 3/4).
- `dataset.yaml` has `path: .` → resolve to an absolute path / run from the dataset dir.
- Kaggle input is read-only → Ultralytics can't write `labels/*.cache` (warning only); copy to `/kaggle/working` if it causes trouble.
- Overlays on 4 sample images (city, highway, rain, night) looked correct.

---

## 5. Steps

### Step 0 — Environment & cleanup (≈ 0.5 day)  · branch `feat/repo-cleanup`
- [ ] Local `.venv` with CPU `torch`, `ultralytics`, `opencv-python`, `pyyaml`, `ipykernel`, `matplotlib`; select it as the notebook kernel in VS Code
- [ ] Generate `requirements.txt`
- [ ] Do the Keep / Move / Delete list above; update `.gitignore`
- [ ] Fix script default config path
- [ ] PR → merge → delete branch

**Done when:** repo matches the target structure; notebooks run in `.venv`.

### Step 1 — Notebook 01: validate the converted dataset (local) · branch `feat/validate-dataset`
- [ ] `src/validate_dataset.py`: image↔label pairing, class IDs, coordinate range, ≥ 3 points, empty-label count, polygons/image, polygon-area stats, random overlays
- [ ] `notebooks/01_validate_dataset.ipynb` calls it on `config/local_dataset.yaml`, shows tables + overlays (incl. empty-label images and extreme cases: biggest/smallest polygons)
- [ ] PR → merge → delete branch

**Done when:** notebook runs top to bottom locally with zero format errors and you've eyeballed the overlays.

### Step 2 — Notebook 02: visualize the dataloader (local, CPU) · branch `feat/dataloader-notebook`
- [ ] `notebooks/02_visualize_dataloader.ipynb` using `src/visualize_loader.py` on `data/road_dataset` (`workers=0`, batch ~5)
- [ ] Checks: masks stay aligned after letterbox/resize; augmented train batches (mosaic, HSV, flip, scale) keep masks on the road; shapes `(B, 3, 640, 640)`; all `cls == 0`; empty-label images load fine; val loader is un-augmented
- [ ] Fix anything misaligned in `src/visualize_loader.py` or the dataset yaml path
- [ ] Delete `scripts/inspect_dataloader.py`
- [ ] PR → merge → delete branch

**Done when:** train and val overlays are correct; nothing trains until this passes.

### Step 3 — Training pipeline + local smoke test · branch `feat/train-baseline`
- [ ] `config/train.yaml` (model `yolo11n-seg`, imgsz 640, epochs 50, batch, seed, project/name)
- [ ] `scripts/train.py`: reads YAML, calls Ultralytics, saves `best.pt` + `results.csv`
- [ ] Local smoke test on CPU: 1 epoch, imgsz ~320, ~20 images (use a tiny subset yaml) — confirms train + val + save work
- [ ] PR → merge → delete branch

**Done when:** `train.py` completes 1 CPU epoch locally without errors.

### Step 4 — Baseline on Kaggle
- [ ] Get `data/road_dataset` onto Kaggle as a dataset (or reuse the Kaggle output you already have); copy to `/kaggle/working` if the read-only cache warning is a problem
- [ ] `notebooks/03_train_kaggle.ipynb`: `git clone` → `pip install -r requirements.txt` → smoke run (1–2 epochs, ~500 images) → full baseline (`yolo11n-seg`, imgsz 640, ~50 epochs)
- [ ] Download `best.pt` + `results.csv`; fill the baseline table (mask mAP50, mAP50-95, precision, recall)

**Done when:** baseline `best.pt` and metrics table exist.

### Step 5 — Evaluation & error analysis (in `cv-toolkit`)
- [ ] Per-image road IoU / Dice in `cv-toolkit` (branch → PR → delete there)
- [ ] Call it from the Kaggle notebook; break down by condition (day/night, weather, highway/city)
- [ ] Collect the 20 worst predictions; categorize failures (shadows, wet road, occlusion, lane markings, polygon simplification)
- [ ] Check if `approx_epsilon_ratio` / `min_area_px` hurt quality

**Done when:** failure modes listed with example images.

### Step 6 — Improve (time-boxed, ≈ 1–2 days)
One change per run, logged in the results table. Order:
- [ ] Larger model (`s` → `m`) / longer training
- [ ] Higher resolution (imgsz 800/960; BDD is 1280×720)
- [ ] Augmentation tuning (HSV for night, mosaic off for last epochs)
- [ ] Label fixes from Step 5 (epsilon, min area, polygon merging)
- [ ] Only if the 8k set is the bottleneck: convert the full BDD100K with `prepare_dataset.py`

**Done when:** best model chosen with a clear comparison table. Stop if two experiments give < 1% IoU gain.

### Step 7 — Export & inference
- [ ] `scripts/predict.py`: image / folder / video → mask overlay
- [ ] Export ONNX; verify outputs match PyTorch; measure FPS / ms per frame

**Done when:** video in → overlay video out, with timing numbers.

### Step 8 — Package & report
- [ ] README (problem, data, pipeline diagram, reproduce steps, results)
- [ ] 3–5 qualitative results + short video/GIF
- [ ] Final report: baseline vs improved, error analysis, limitations, future work
- [ ] Tag `v1.0`

**Done when:** a stranger can clone, run, and reproduce your numbers.

---

## 6. Schedule (fastest path ≈ 5–6 days)
| Day | Steps |
|-----|-------|
| 1 | 0 (env + cleanup), 1 (validate notebook), 2 (dataloader notebook) |
| 2 | 3 (train script + smoke), 4 (Kaggle baseline) |
| 3 | 5 (evaluation) |
| 4–5 | 6 (improve, time-boxed) |
| 6 | 7–8 (export, README, report) |

## 7. Rules to stay fast
1. Nothing trains before Step 2 passes and the local smoke test (Step 3) passes.
2. One change per experiment; always log it.
3. Stop improving when two experiments give < 1% IoU gain.
4. Commit via a feature branch + PR for every step.

## 8. Status
- [x] Mask → YOLO conversion (`src/mask_to_yolo.py`) and prep script
- [x] Dataloader helper + overlay rendering (`src/visualize_loader.py`)
- [x] 8k converted dataset exists and was spot-validated (see §4)
- [ ] **Next: Step 0 (env + cleanup), then Step 1 (validate notebook)**
