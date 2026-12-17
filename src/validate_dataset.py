"""Validate a YOLO-seg dataset (single class `road`): pairing, format, polygon stats, overlays."""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

Polygon = list[tuple[float, float]]


@dataclass
class LabelParse:
    polygons: list[Polygon] = field(default_factory=list)
    bad_class: bool = False
    odd_coordinate_count: bool = False
    fewer_than_3_points: bool = False
    out_of_range: bool = False
    unparseable: bool = False


def parse_label_file(path: Path, expected_class: int = 0) -> LabelParse:
    """Parse one label file. Problems are recorded as flags, never raised."""
    res = LabelParse()
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls = float(parts[0])
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            res.unparseable = True
            continue
        if cls != expected_class or cls != int(cls):
            res.bad_class = True
        if len(vals) % 2:
            res.odd_coordinate_count = True
            continue
        if len(vals) < 6:
            res.fewer_than_3_points = True
            continue
        if any(v < 0.0 or v > 1.0 for v in vals):
            res.out_of_range = True
        res.polygons.append(list(zip(vals[0::2], vals[1::2])))
    return res


def polygon_area(poly: Polygon) -> float:
    """Shoelace area in normalized units (fraction of the image)."""
    x = np.array([p[0] for p in poly])
    y = np.array([p[1] for p in poly])
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0, "mean": 0, "median": 0, "max": 0}
    return {
        "min": min(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "max": max(values),
    }


ERROR_FIELDS = [
    "images_without_label",
    "labels_without_image",
    "bad_class",
    "odd_coordinate_count",
    "fewer_than_3_points",
    "out_of_range",
    "unparseable",
]


@dataclass
class SplitReport:
    split: str
    n_images: int = 0
    n_labels: int = 0
    n_empty_labels: int = 0
    images_without_label: list[str] = field(default_factory=list)
    labels_without_image: list[str] = field(default_factory=list)
    bad_class: list[str] = field(default_factory=list)
    odd_coordinate_count: list[str] = field(default_factory=list)
    fewer_than_3_points: list[str] = field(default_factory=list)
    out_of_range: list[str] = field(default_factory=list)
    unparseable: list[str] = field(default_factory=list)
    polygons_per_image: dict[str, float] = field(default_factory=dict)
    polygon_area_fractions: list[float] = field(default_factory=list)
    n_tiny: int = 0
    stems: list[str] = field(default_factory=list)  # images that have a label file
    empty_stems: list[str] = field(default_factory=list)
    largest: list[tuple[str, float]] = field(default_factory=list)   # (stem, area) per-image max polygon
    smallest: list[tuple[str, float]] = field(default_factory=list)  # (stem, area) per-image min polygon
    image_paths: dict[str, Path] = field(default_factory=dict)
    label_dir: Path | None = None

    @property
    def n_errors(self) -> int:
        return sum(len(getattr(self, f)) for f in ERROR_FIELDS)

    @property
    def ok(self) -> bool:
        return self.n_errors == 0

    def to_dict(self) -> dict:
        d = {"split": self.split, "n_images": self.n_images, "n_labels": self.n_labels,
             "n_empty_labels": self.n_empty_labels, "n_tiny_polygons": self.n_tiny,
             "n_polygons": len(self.polygon_area_fractions)}
        for f in ERROR_FIELDS:
            d[f"err_{f}"] = len(getattr(self, f))
        for k, v in self.polygons_per_image.items():
            d[f"polys_per_img_{k}"] = round(v, 2)
        return d


def validate_split(root: Path, split: str, image_exts, tiny_frac: float = 0.001) -> SplitReport:
    root = Path(root)
    img_dir, lbl_dir = root / "images" / split, root / "labels" / split
    exts = {e.lower() for e in image_exts}
    images = {p.stem: p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in exts}
    labels = {p.stem: p for p in sorted(lbl_dir.glob("*.txt"))}

    rep = SplitReport(split=split, n_images=len(images), n_labels=len(labels),
                      image_paths=images, label_dir=lbl_dir)
    rep.images_without_label = sorted(set(images) - set(labels))
    rep.labels_without_image = sorted(set(labels) - set(images))

    counts, per_image_max, per_image_min = [], [], []
    for stem in sorted(set(images) & set(labels)):
        parse = parse_label_file(labels[stem])
        for f in ("bad_class", "odd_coordinate_count", "fewer_than_3_points", "out_of_range", "unparseable"):
            if getattr(parse, f):
                getattr(rep, f).append(stem)
        rep.stems.append(stem)
        areas = [polygon_area(p) for p in parse.polygons]
        counts.append(len(areas))
        if not areas:
            rep.n_empty_labels += 1
            rep.empty_stems.append(stem)
            continue
        rep.polygon_area_fractions.extend(areas)
        rep.n_tiny += sum(a < tiny_frac for a in areas)
        per_image_max.append((stem, max(areas)))
        per_image_min.append((stem, min(areas)))

    rep.polygons_per_image = _stats(counts)
    rep.largest = sorted(per_image_max, key=lambda t: -t[1])
    rep.smallest = sorted(per_image_min, key=lambda t: t[1])
    return rep


def render_overlay(image_path: Path, label_path: Path, alpha: float = 0.5, max_width: int = 640) -> np.ndarray:
    """Return an RGB image with road polygons filled (green) and outlined."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"cannot read image {image_path}")
    h, w = bgr.shape[:2]
    fill = bgr.copy()
    polys = [np.round(np.array(p) * [w, h]).astype(np.int32) for p in parse_label_file(label_path).polygons]
    cv2.fillPoly(fill, polys, (0, 200, 0))
    out = cv2.addWeighted(fill, alpha, bgr, 1 - alpha, 0)
    cv2.polylines(out, polys, True, (0, 255, 255), 1)
    if w > max_width:
        out = cv2.resize(out, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def pick_examples(report: SplitReport, cfg: dict) -> dict[str, list[str]]:
    """Deterministic example stems: random / largest / smallest polygon / empty label."""
    rng = random.Random(cfg.get("seed", 0))
    n_rand = min(cfg["n_random_overlays"], len(report.stems))
    n_ext, n_empty = cfg["n_extreme_overlays"], cfg["n_empty_overlays"]
    return {
        "random": rng.sample(report.stems, n_rand),
        "largest": [s for s, _ in report.largest[:n_ext]],
        "smallest": [s for s, _ in report.smallest[:n_ext]],
        "empty": rng.sample(report.empty_stems, min(n_empty, len(report.empty_stems))),
    }


def assert_expected(report: SplitReport, expected: dict | None) -> None:
    """Raise AssertionError with a readable diff if counts differ from `expected` (None skips)."""
    if not expected:
        return
    actual = {"images": report.n_images, "empty_labels": report.n_empty_labels}
    diffs = [f"  {k}: expected {v}, got {actual[k]}" for k, v in expected.items() if v is not None and actual[k] != v]
    if diffs:
        raise AssertionError(f"[{report.split}] count mismatch:\n" + "\n".join(diffs))


def make_montage(tiles: list[np.ndarray], cols: int = 4, tile_width: int = 320, labels: list[str] | None = None) -> np.ndarray:
    """Tile RGB images into one grid image (small, so notebook outputs stay light)."""
    out = []
    for i, t in enumerate(tiles):
        h, w = t.shape[:2]
        t = cv2.resize(t, (tile_width, round(h * tile_width / w)), interpolation=cv2.INTER_AREA).copy()
        if labels:
            txt = labels[i][:40]
            (tw, th_), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(t, (0, 0), (tw + 8, th_ + 8), (0, 0, 0), -1)  # dark strip so text stays readable
            cv2.putText(t, txt, (4, th_ + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(t)
    th = max(t.shape[0] for t in out)
    rows = []
    for r in range(0, len(out), cols):
        row = [np.pad(t, ((0, th - t.shape[0]), (0, 0), (0, 0))) for t in out[r:r + cols]]
        row += [np.zeros_like(row[0])] * (cols - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


# ---------------------------------------------------------------------------
# Suspect-label EDA: heuristics that flag labels which are well-formed but
# probably wrong (e.g. road covering the sky, road missing). Report only.
# ---------------------------------------------------------------------------
SUSPECT_RULES = ["empty", "huge_area", "reaches_top", "tiny_area", "low_reach"]


def image_features(report: SplitReport) -> list[dict]:
    """Per-image geometry features (normalized units) for every image that has a label file."""
    rows = []
    for stem in report.stems:
        polys = parse_label_file(report.label_dir / f"{stem}.txt").polygons
        areas = [polygon_area(p) for p in polys]
        ys = [y for p in polys for _, y in p]
        rows.append({
            "stem": stem,
            "n_polygons": len(polys),
            "total_area": sum(areas),
            "max_area": max(areas, default=0.0),
            "top_y": min(ys, default=np.nan),      # highest road point (0 = top of frame)
            "bottom_y": max(ys, default=np.nan),   # lowest road point (1 = bottom of frame)
        })
    return rows


def flag_suspects(rows: list[dict], cfg: dict) -> list[dict]:
    """Add boolean columns for each rule in SUSPECT_RULES plus `any_flag` and `any_non_empty_flag`.

    empty        no road polygon at all
    huge_area    total road area > cfg['huge_total_area']      (road swallowing buildings/sky)
    reaches_top  road point above cfg['reaches_top_y']          (road above the horizon)
    tiny_area    0 < total road area < cfg['tiny_total_area']   (almost no road labelled)
    low_reach    road never gets below cfg['low_reach_y']       (road absent near the camera)
    """
    out = []
    for r in rows:
        has = r["n_polygons"] > 0
        f = dict(r)
        f["empty"] = not has
        f["huge_area"] = has and r["total_area"] > cfg["huge_total_area"]
        f["reaches_top"] = has and r["top_y"] < cfg["reaches_top_y"]
        f["tiny_area"] = has and r["total_area"] < cfg["tiny_total_area"]
        f["low_reach"] = has and r["bottom_y"] < cfg["low_reach_y"]
        f["n_flags"] = sum(f[k] for k in SUSPECT_RULES)
        f["any_flag"] = f["n_flags"] > 0
        f["any_non_empty_flag"] = any(f[k] for k in SUSPECT_RULES if k != "empty")
        out.append(f)
    return out
