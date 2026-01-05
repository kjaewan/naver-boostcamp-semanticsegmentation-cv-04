# Usage:
#   python -m utils.ROI_segmentation.get_ROIbbox_from_GT --config experiments/exp.yaml
#   python -m utils.ROI_segmentation.get_ROIbbox_from_GT --config experiments/exp.yaml --out_dir ./data/rois
#   python -m utils.ROI_segmentation.get_ROIbbox_from_GT --config experiments/exp.yaml --opts roi.margin_ratio=0.05
#
# Output:
#   <out_dir>/roi_fold{fold}.csv
#   <out_dir>/roi_meta_fold{fold}.json


from __future__ import annotations

import os
import json
import argparse
from datetime import datetime
from typing import Dict, Any

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from omegaconf import OmegaConf

from utils.ROI_segmentation.roi import bbox_from_label_json, default_roi_groups


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to yaml config")
    p.add_argument("--opts", nargs="*", default=[], help="Override config, e.g. roi.margin_ratio=0.05")
    p.add_argument("--out_dir", type=str, default=None, help="output dir (default: <cfg.data.split_dir>/../rois)")
    p.add_argument("--out_name", type=str, default=None, help="output csv filename (default: roi_fold{fold}.csv)")
    return p.parse_args()


def load_cfg(args):
    cfg = OmegaConf.load(args.config)
    if args.opts:
        override_cfg = OmegaConf.from_dotlist(args.opts)
        cfg = OmegaConf.merge(cfg, override_cfg)
    OmegaConf.resolve(cfg)
    return cfg


def _get_roi_cfg(cfg) -> Dict[str, Any]:
    """
    Read roi config with safe defaults.
    You can put this in yaml (optional):
      roi:
        margin_ratio: 0.05
        margin_px: 0
        min_size: 32
    """
    roi = getattr(cfg, "roi", None)
    if roi is None:
        return {"margin_ratio": 0.0, "margin_px": 0, "min_size": 1}
    return {
        "margin_ratio": float(getattr(roi, "margin_ratio", 0.0)),
        "margin_px": int(getattr(roi, "margin_px", 0)),
        "min_size": int(getattr(roi, "min_size", 1)),
    }


def main():
    args = parse_args()
    cfg = load_cfg(args)

    fold = int(cfg.data.fold)
    image_root = str(cfg.data.image_root)
    label_root = str(cfg.data.label_root)

    split_csv = os.path.join(str(cfg.data.split_dir), f"split_fold{fold}.csv")
    if not os.path.isfile(split_csv):
        raise FileNotFoundError(f"split csv not found: {split_csv}")

    split_df = pd.read_csv(split_csv)
    if not {"image_rel", "label_rel"}.issubset(split_df.columns):
        raise ValueError(f"split csv must contain columns: image_rel, label_rel. Got: {list(split_df.columns)}")

    # output dir
    if args.out_dir is None:
        # ./data/splits -> ./data/rois
        out_dir = os.path.normpath(os.path.join(str(cfg.data.split_dir), "..", "rois")) #path문자열 정규화
    else:
        out_dir = str(args.out_dir)

    os.makedirs(out_dir, exist_ok=True)

    out_name = args.out_name if args.out_name is not None else f"roi_fold{fold}.csv"
    out_csv_path = os.path.join(out_dir, out_name)
    out_meta_path = os.path.join(out_dir, f"roi_meta_fold{fold}.json")

    groups = default_roi_groups()
    roi_cfg = _get_roi_cfg(cfg)

    rows = []
    for r in tqdm(split_df.itertuples(index=False), total=len(split_df)):
        image_rel = getattr(r, "image_rel")
        label_rel = getattr(r, "label_rel")

        img_path = os.path.join(image_root, image_rel)
        lab_path = os.path.join(label_root, label_rel)

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        h, w = img.shape[:2]

        finger_box = bbox_from_label_json(
            label_json_path=lab_path,
            target_labels=groups["finger"],
            img_w=w, img_h=h,
            **roi_cfg,
        )
        carpal_box = bbox_from_label_json(
            label_json_path=lab_path,
            target_labels=groups["carpal"],
            img_w=w, img_h=h,
            **roi_cfg,
        )

        base = {k: getattr(r, k) for k in split_df.columns}  # keep original columns
        base.update({
            "img_w": int(w),
            "img_h": int(h),

            "finger_present": int(finger_box.present),
            "finger_x1": int(finger_box.x1),
            "finger_y1": int(finger_box.y1),
            "finger_x2": int(finger_box.x2),
            "finger_y2": int(finger_box.y2),

            "carpal_present": int(carpal_box.present),
            "carpal_x1": int(carpal_box.x1),
            "carpal_y1": int(carpal_box.y1),
            "carpal_x2": int(carpal_box.x2),
            "carpal_y2": int(carpal_box.y2),
        })
        rows.append(base)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv_path, index=False)

    meta = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config_path": str(args.config),
        "fold": fold,
        "split_csv": split_csv,
        "image_root": image_root,
        "label_root": label_root,
        "roi_cfg": roi_cfg,
        "roi_groups": groups,
        "bbox_format": "(x1,y1,x2,y2) with x2/y2 exclusive; crop via img[y1:y2, x1:x2]",
    }
    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n[Done] ROI CSV saved:", out_csv_path)
    print("[Done] ROI META saved:", out_meta_path)
    print("\nExample row:")
    print(out_df.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
