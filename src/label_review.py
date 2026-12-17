"""Manual review of suspect labels: build a tiered queue, show numbered pages, record decisions in YAML.

Decisions live in `config/label_fixes.yaml`:
    drop:      stems to exclude from the cleaned dataset, per split
    reviewed:  stems already looked at (so the queue skips them), per split
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.validate_dataset import SplitReport, flag_suspects, image_features, make_montage, render_overlay

TIER_NAMES = {
    1: "multi-flag (2+ rules)",
    2: "huge_area / tiny_area",
    3: "reaches_top",
    4: "empty / low_reach",
}


def assign_tier(row) -> int:
    if row["n_flags"] >= 2:
        return 1
    if row["huge_area"] or row["tiny_area"]:
        return 2
    if row["reaches_top"]:
        return 3
    return 4  # empty or low_reach only


def build_review_queue(reports: dict[str, SplitReport], suspect_cfg: dict) -> pd.DataFrame:
    """One row per flagged image: split, stem, tier, flags. Ordered val first, then by tier, then stem."""
    from src.validate_dataset import SUSPECT_RULES

    frames = []
    for split, rep in reports.items():
        df = pd.DataFrame(flag_suspects(image_features(rep), suspect_cfg))
        df = df[df["any_flag"]].copy()
        df["split"] = split
        df["tier"] = df.apply(assign_tier, axis=1)
        df["flags"] = df[SUSPECT_RULES].apply(lambda r: ",".join(k for k in SUSPECT_RULES if r[k]), axis=1)
        frames.append(df[["split", "tier", "stem", "flags", "total_area", "top_y", "bottom_y"]])
    q = pd.concat(frames, ignore_index=True)
    q["_split_order"] = q["split"].map({"val": 0, "train": 1})
    q = q.sort_values(["_split_order", "tier", "stem"]).drop(columns="_split_order")
    return q.reset_index(drop=True)


# ---------------------------------------------------------------- decisions file
def load_fixes(path: Path) -> dict:
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.exists() else None
    data = data or {}
    for key in ("drop", "reviewed"):
        data.setdefault(key, {})
        for split in ("train", "val"):
            data[key].setdefault(split, [])
    return data


def save_fixes(path: Path, fixes: dict) -> None:
    out = {k: {s: sorted(set(v)) for s, v in fixes[k].items()} for k in ("drop", "reviewed")}
    Path(path).write_text(
        "# Label review decisions (edited by notebooks/01b_review_labels.ipynb).\n"
        "# drop: images excluded from the cleaned dataset. reviewed: images already looked at.\n"
        + yaml.safe_dump(out, sort_keys=False, default_flow_style=False)
    )


def status(queue: pd.DataFrame, fixes: dict) -> pd.DataFrame:
    """Progress table: flagged / reviewed / dropped per split and tier."""
    rows = []
    for (split, tier), g in queue.groupby(["split", "tier"]):
        reviewed = g["stem"].isin(fixes["reviewed"][split])
        dropped = g["stem"].isin(fixes["drop"][split])
        rows.append({"split": split, "tier": tier, "name": TIER_NAMES[tier], "flagged": len(g),
                     "reviewed": int(reviewed.sum()), "dropped": int(dropped.sum())})
    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------- review pages
class Page:
    def __init__(self, split: str, tier: int, stems: list[str], remaining_after: int):
        self.split, self.tier, self.stems, self.remaining_after = split, tier, stems, remaining_after


def next_page(queue: pd.DataFrame, fixes: dict, reports: dict[str, SplitReport], split: str, tier: int,
              per_page: int = 12, tile_width: int = 360, alpha: float = 0.4):
    """Return the next unreviewed page and the montage (RGB array) with numbered tiles; None if finished."""
    g = queue[(queue["split"] == split) & (queue["tier"] == tier)]
    todo = g[~g["stem"].isin(fixes["reviewed"][split])]
    if todo.empty:
        return None, None
    batch = todo.head(per_page)
    rep = reports[split]
    tiles, labels = [], []
    for i, (_, row) in enumerate(batch.iterrows(), start=1):
        tiles.append(render_overlay(rep.image_paths[row["stem"]], rep.label_dir / f"{row['stem']}.txt",
                                    alpha=alpha, max_width=tile_width))
        labels.append(f"#{i} {row['flags']}")
    # number prefix is drawn by make_montage's label (truncated), keep it short
    grid = make_montage(tiles, cols=4, tile_width=tile_width, labels=[lab[:40] for lab in labels])
    return Page(split, tier, batch["stem"].tolist(), len(todo) - len(batch)), grid


def commit(fixes_path: Path, fixes: dict, page: Page, bad: list[int]) -> None:
    """Mark every stem on the page reviewed; numbers in `bad` (1-based) are added to the drop list."""
    bad_set = set(bad)
    invalid = [b for b in bad_set if not 1 <= b <= len(page.stems)]
    if invalid:
        raise ValueError(f"numbers out of range 1..{len(page.stems)}: {invalid}")
    for i, stem in enumerate(page.stems, start=1):
        fixes["reviewed"][page.split].append(stem)
        if i in bad_set:
            fixes["drop"][page.split].append(stem)
    for key in ("drop", "reviewed"):
        fixes[key][page.split] = sorted(set(fixes[key][page.split]))
    save_fixes(fixes_path, fixes)
    print(f"saved: {len(bad_set)} dropped on this page; {page.remaining_after} left in this tier")


def undo(fixes_path: Path, fixes: dict, split: str, stems: list[str]) -> None:
    """Take stems back out of the drop list (they stay marked reviewed)."""
    fixes["drop"][split] = [s for s in fixes["drop"][split] if s not in set(stems)]
    save_fixes(fixes_path, fixes)
