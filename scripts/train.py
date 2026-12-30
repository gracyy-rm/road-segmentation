"""Train YOLO-seg from a YAML config (local CPU smoke test or Kaggle GPU).

    python scripts/train.py --config config/train.yaml
    python scripts/train.py --config config/train_smoke.yaml
    python scripts/train.py --config config/train.yaml --override train.epochs=5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import train_utils as tu  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--override", action="append", default=[], help="a.b=value (repeatable)")
    args = ap.parse_args()

    cfg = tu.apply_overrides(tu.load_config(args.config), args.override)
    data_cfg, model_cfg, tr = cfg["data"], cfg["model"], dict(cfg["train"])

    run_dir = Path(tr["project"]) / tr["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    run_dir = run_dir.resolve()

    # dataset: optional copy (read-only input) -> optional subset
    dataset = Path(data_cfg["dataset_dir"])
    if data_cfg.get("copy_to"):
        dataset = tu.copy_dataset(dataset, data_cfg["copy_to"])
    sub = data_cfg.get("subset") or {}
    if sub.get("enabled"):
        dataset = tu.make_subset(dataset, run_dir / "subset", sub["n_train"], sub["n_val"], sub.get("seed", 0))
    data_yaml = tu.write_data_yaml(dataset, run_dir / "data.yaml")

    device = tu.resolve_device(tr.pop("device", "auto"))
    tr.update(project=str(run_dir.parent), name=run_dir.name, exist_ok=True, deterministic=True)
    print(f"[train] dataset={dataset} device={device} run_dir={run_dir}")

    from ultralytics import YOLO
    import torch
    import ultralytics

    loss_cfg = cfg.get("loss") or {}
    dice, boundary = float(loss_cfg.get("dice") or 0), float(loss_cfg.get("boundary") or 0)
    bce = float(loss_cfg.get("bce", 1.0))
    if dice or boundary or bce != 1.0:
        from src.losses import use_mask_loss

        use_mask_loss(dice, boundary, bce)
        print(f"[train] mask loss = {bce} * BCE + {dice} * Dice + {boundary} * Boundary")

    t0 = time.time()
    model = YOLO(model_cfg["weights"])
    results = model.train(data=str(data_yaml), device=device, **tr)
    metrics = tu.collect_metrics(results)  # final validation of best.pt

    summary = {
        "config": cfg,
        "git_commit": tu.git_commit(REPO),
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "device": str(device),
        "seconds": round(time.time() - t0, 1),
        "metrics": metrics,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"[train] done in {summary['seconds']}s -> {run_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
