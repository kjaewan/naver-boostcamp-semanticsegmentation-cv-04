# utils/roi.py
# ROI utilities for GT-based bbox extraction.
# - Designed to be imported by other modules (train/infer/roi-crop pipelines).
# GT(json)으로부터 특정 label을 골라서 finger/carpal ROI을 만듬
# point의 min,max로 bbox을 만들고 margin/clip/min_size등을 처리해 (x1,x2,y1,y2)을 리턴

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Dict, Tuple, List, Optional

import numpy as np


@dataclass(frozen=True)
class BBox:
    """Pixel-space bbox in (x1, y1, x2, y2) with x2/y2 as exclusive."""
    x1: int
    y1: int
    x2: int
    y2: int
    present: bool

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    def height(self) -> int:
        return max(0, self.y2 - self.y1)


def _bbox_from_points(points_list: List[np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    """
    Compute (min_x, min_y, max_x, max_y) from a list of (N,2) arrays.
    Returns None if empty.
    """
    if not points_list:
        return None
    pts = np.concatenate(points_list, axis=0)  # (K,2)
    xs = pts[:, 0]
    ys = pts[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())

#float bbox -> int bbox
#안전검사
def _expand_and_clip_bbox(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    img_w: int,
    img_h: int,
    margin_ratio: float = 0.0,
    margin_px: int = 0,
    min_size: int = 1,
) -> Tuple[int, int, int, int]:
    """
    Convert float bbox to int bbox (exclusive end) + expand + clip.
    """
    # Convert to pixel-inclusive bounds first
    x1 = math.floor(min_x)
    y1 = math.floor(min_y)
    x2 = math.ceil(max_x) + 1 #exclusive end
    y2 = math.ceil(max_y) + 1

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    # Expand by ratio and px
    pad_x = int(round(bw * float(margin_ratio))) + int(margin_px)
    pad_y = int(round(bh * float(margin_ratio))) + int(margin_px)

    x1 -= pad_x
    y1 -= pad_y
    x2 += pad_x
    y2 += pad_y

    # Clip
    x1 = max(0, min(int(x1), img_w - 1))
    y1 = max(0, min(int(y1), img_h - 1))
    x2 = max(1, min(int(x2), img_w))
    y2 = max(1, min(int(y2), img_h))

    # Enforce min_size (keep center, expand if needed)
    bw = x2 - x1
    bh = y2 - y1
    if bw < min_size:
        cx = (x1 + x2) / 2.0
        half = min_size / 2.0
        x1 = int(math.floor(cx - half))
        x2 = x1 + int(min_size)
    if bh < min_size:
        cy = (y1 + y2) / 2.0
        half = min_size / 2.0
        y1 = int(math.floor(cy - half))
        y2 = y1 + int(min_size)

    # Clip again after min_size
    x1 = max(0, min(int(x1), img_w - 1))
    y1 = max(0, min(int(y1), img_h - 1))
    x2 = max(1, min(int(x2), img_w))
    y2 = max(1, min(int(y2), img_h))

    # Final safety: ensure non-empty
    if x2 <= x1:
        x2 = min(img_w, x1 + 1)
    if y2 <= y1:
        y2 = min(img_h, y1 + 1)

    return int(x1), int(y1), int(x2), int(y2)


def bbox_from_label_json(
    label_json_path: str,
    target_labels: Sequence[str],
    img_w: int,
    img_h: int,
    margin_ratio: float = 0.0,
    margin_px: int = 0,
    min_size: int = 1,
) -> BBox:
    """
    Extract a bbox that tightly covers all polygons whose ann["label"] is in target_labels.
    - Uses polygon points directly (fast; no rasterization).
    - Returns present=False if no matching labels exist.

    Note:
      - Output bbox is in pixel coords with x2/y2 as exclusive (for numpy slicing).
    """
    target = set(map(str, target_labels))

    with open(label_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    points_list: List[np.ndarray] = []
    for ann in data.get("annotations", []):
        cls = str(ann.get("label", ""))
        if cls not in target:
            continue

        pts = np.asarray(ann.get("points", []), dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 1:
            continue
        points_list.append(pts)

    raw = _bbox_from_points(points_list)
    if raw is None:
        return BBox(x1=0, y1=0, x2=img_w, y2=img_h, present=False)

    min_x, min_y, max_x, max_y = raw
    x1, y1, x2, y2 = _expand_and_clip_bbox(
        min_x=min_x,
        min_y=min_y,
        max_x=max_x,
        max_y=max_y,
        img_w=int(img_w),
        img_h=int(img_h),
        margin_ratio=float(margin_ratio),
        margin_px=int(margin_px),
        min_size=int(min_size),
    )
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2, present=True)


def default_roi_groups() -> Dict[str, List[str]]:
    """
    Default ROI groups per your spec.
    Feel free to override in caller code if needed.
    """
    finger = [
        "finger-1", "finger-2", "finger-4", "finger-5",
        "finger-8", "finger-9", "finger-12", "finger-13",
        "finger-16", "finger-17",
    ]
    carpal = [
        "Trapezium", "Trapezoid", "Capitate", "Hamate",
        "Scaphoid", "Lunate", "Triquetrum", "Pisiform",
    ]
    return {"finger": finger, "carpal": carpal}
