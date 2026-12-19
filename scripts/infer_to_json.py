"""Run the trained model on a split and write GT + prediction jsons for cv-toolkit.

    python scripts/infer_to_json.py --config config/eval.yaml
    python scripts/infer_to_json.py --config config/eval.yaml --override data.limit=20

Then evaluate with  cvcore.SegDatasetEvaluator(<out>/gt, <out>/pred)  (see notebooks/04_evaluate.ipynb).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from PIL import Image  # noqa: E402

from src import eval_utils as eu  # noqa: E402
from src import train_utils as tu  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="config/eval.yaml")
    ap.add_argument("--override", action="append", default=[], help="a.b=value (repeatable)")
    args = ap.parse_args()

    cfg = tu.apply_overrides(tu.load_config(args.config), args.override)
    data, pr, proxy = cfg["data"], dict(cfg["predict"]), cfg["proxy"]
    out = Path(cfg["out"]["dir"])
    (out / "gt").mkdir(parents=True, exist_ok=True)
    (out / "pred").mkdir(parents=True, exist_ok=True)

    dataset = Path(data["dataset_dir"])
    images = eu.list_images(dataset, data["split"], data.get("limit"))
    bdd = eu.load_bdd_attributes(data.get("bdd_labels_json"))
    device = tu.resolve_device(pr.pop("device", "auto"))
    batch = int(pr.pop("batch", 8))
    print(f"[eval] {len(images)} images from {dataset}/{data['split']}  device={device}  weights={cfg['model']['weights']}")

    from ultralytics import YOLO

    model = YOLO(cfg["model"]["weights"])
    t0 = time.time()
    n_pred = 0
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        results = model.predict([str(p) for p in chunk], device=device, verbose=False, **pr)
        for img_path, res in zip(chunk, results):
            with Image.open(img_path) as im:
                size = im.size
                attrs = dict(bdd.get(img_path.stem, {}))
                attrs.update(eu.brightness_attributes(im, proxy["dark_below"], proxy["dim_below"]))
            label = dataset / "labels" / data["split"] / f"{img_path.stem}.txt"
            gt = eu.gt_record(img_path, label, size, attrs)
            pred = eu.pred_record(img_path, res, size)
            n_pred += len(pred["predictions"])
            (out / "gt" / f"{img_path.stem}.json").write_text(json.dumps(gt))
            (out / "pred" / f"{img_path.stem}.json").write_text(json.dumps(pred))
        print(f"[eval] {min(i + batch, len(images))}/{len(images)}  ({time.time() - t0:.0f}s)", flush=True)

    info = {"config": cfg, "git_commit": tu.git_commit(REPO), "images": len(images),
            "predictions": n_pred, "seconds": round(time.time() - t0, 1),
            "attributes": "BDD labels + brightness proxy" if bdd else "brightness proxy only (no BDD labels json)"}
    (out / "eval_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"[eval] done in {info['seconds']}s -> {out}")


if __name__ == "__main__":
    main()
