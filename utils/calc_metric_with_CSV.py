import os
import json
import argparse
import datetime

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from omegaconf import OmegaConf


# ----------------------------
# Config
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to yaml config")
    p.add_argument(
        "--opts",
        nargs="*",
        default=[],
        help="hahaha",
    )
    p.add_argument("--worst_k", type=int, default=10, help="how many worst images to print")
    p.add_argument("--worst_class_k", type=int, default=5, help="per worst image, show lowest K classes")
    return p.parse_args()


def load_cfg(args):
    cfg = OmegaConf.load(args.config)
    if args.opts:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.opts))
    OmegaConf.resolve(cfg)
    return cfg


# ----------------------------
# Constants (same as your code)
# ----------------------------
CLASSES = [
    "finger-1", "finger-2", "finger-3", "finger-4", "finger-5",
    "finger-6", "finger-7", "finger-8", "finger-9", "finger-10",
    "finger-11", "finger-12", "finger-13", "finger-14", "finger-15",
    "finger-16", "finger-17", "finger-18", "finger-19", "Trapezium",
    "Trapezoid", "Capitate", "Hamate", "Scaphoid", "Lunate",
    "Triquetrum", "Pisiform", "Radius", "Ulna",
]
CLASS2IND = {v: i for i, v in enumerate(CLASSES)}


# ----------------------------
# RLE utils (reused)
# ----------------------------
def decode_rle_to_mask(rle, height, width):
    """
    rle: string like 'start len start len ...'
    returns: (H, W) uint8 mask {0,1}
    """
    if rle is None:
        return np.zeros((height, width), dtype=np.uint8)

    rle = str(rle)
    if rle.strip() == "" or rle.lower() == "nan":
        return np.zeros((height, width), dtype=np.uint8)

    s = rle.split()
    starts = np.asarray(s[0:][::2], dtype=int)
    lengths = np.asarray(s[1:][::2], dtype=int)
    starts -= 1
    ends = starts + lengths

    img = np.zeros(height * width, dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    return img.reshape(height, width)


# ----------------------------
# JSON -> mask (GT)
# ----------------------------
def _points_to_np(points, sx=1.0, sy=1.0):
    """
    points can be:
      - [[x,y], [x,y], ...]
      - [{"x":..., "y":...}, ...]
    """
    if len(points) == 0:
        return None

    if isinstance(points[0], dict):
        arr = np.array([[p["x"], p["y"]] for p in points], dtype=np.float32)
    else:
        arr = np.array(points, dtype=np.float32)

    #좌표를 sx,sy비율로 scale up하고 이후 반올림
    arr[:, 0] *= sx
    arr[:, 1] *= sy
    arr = np.round(arr).astype(np.int32)
    return arr


def load_gt_masks_from_json(json_path, out_h, out_w, img_h, img_w):
    """
    Build per-class GT masks (H,W) at (out_h,out_w).

    We scale polygon coordinates from (img_h,img_w) -> (out_h,out_w)
    because prediction RLE is typically encoded on output_size.

    Returns:
      gt_masks: dict[class_name] = uint8 mask {0,1}
    """
    gt_masks = {c: np.zeros((out_h, out_w), dtype=np.uint8) for c in CLASSES}

    if not os.path.isfile(json_path):
        return gt_masks

    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    # common formats:
    # - {"annotations":[{"label":..., "points":[...]}...]}
    # - {"shapes":[{"label":..., "points":[...]}...]} (labelme-like)
    # - [{"label":..., "points":[...]}...] (list)
    if isinstance(obj, dict) and "annotations" in obj:
        ann_list = obj["annotations"]
    elif isinstance(obj, dict) and "shapes" in obj:
        ann_list = obj["shapes"]
    elif isinstance(obj, list):
        ann_list = obj
    else:
        ann_list = []

    sx = float(out_w) / float(img_w)
    sy = float(out_h) / float(img_h)

    for ann in ann_list:
        label = ann.get("label", None) if isinstance(ann, dict) else None
        points = ann.get("points", None) if isinstance(ann, dict) else None
        if label is None or points is None:
            continue
        if label not in gt_masks:
            continue

        poly = _points_to_np(points, sx=sx, sy=sy)
        if poly is None or len(poly) < 3: #꼭짓점 3개 이상 있어야 면 만들수있음
            continue

        cv2.fillPoly(gt_masks[label], [poly], 1)

    return gt_masks


# ----------------------------
# Metrics
# ----------------------------
def dice_score(pred, gt, eps=1e-7):
    """
    pred, gt: uint8 or bool arrays {0,1} with same shape
    Convention:
      - if both empty -> 1.0
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    pred_sum = pred.sum()
    gt_sum = gt.sum()

    if pred_sum == 0 and gt_sum == 0:
        return 1.0

    inter = np.logical_and(pred, gt).sum()
    return float((2.0 * inter + eps) / (pred_sum + gt_sum + eps))


# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    full_cfg = load_cfg(args)

    cfg = full_cfg.infer
    data_cfg = getattr(full_cfg, "data", None)


    fold = int(data_cfg.fold)
    split_dir = str(data_cfg.split_dir)
    split_csv = os.path.join(split_dir, f"split_fold{fold}.csv")

    if not os.path.isfile(split_csv):
        raise FileNotFoundError(f"split csv not found: {split_csv}")


    image_root = str(data_cfg.image_root)
    label_root = str(data_cfg.label_root)


    out_size = int(cfg.output_size)

    #이건 yaml에서 받는거 아님
    worst_k = int(args.worst_k)
    worst_class_k = int(args.worst_class_k)

    split_name = "valid"
    model_name = str(full_cfg.exp.name)
    pred_csv = f"val_output_{model_name}_fold{fold}.csv"

    if not os.path.isfile(pred_csv):
        raise FileNotFoundError(f"pred csv not found: {pred_csv}")
    
    
    
    # Load split CSV
    split_df = pd.read_csv(split_csv)
    val_df = split_df[split_df["split"] == split_name].copy()

    # Normalize columns
    # expected columns: image_rel, label_rel, split
    if "image_rel" not in val_df.columns or "label_rel" not in val_df.columns:
        raise ValueError("split csv must contain columns: image_rel, label_rel, split")

    val_df["image_name"] = val_df["image_rel"].apply(lambda x: os.path.basename(str(x)))

    val_items = val_df[["image_rel", "label_rel", "image_name"]].to_dict("records")
    print(f"[VAL] split='{split_name}' images: {len(val_items)}")


    # Load prediction CSV
    pred_df = pd.read_csv(pred_csv)
    # expected columns: image_name, class, rle
    if not all(c in pred_df.columns for c in ["image_name", "class", "rle"]):
        raise ValueError("pred csv must contain columns: image_name, class, rle")

    pred_df["image_name"] = pred_df["image_name"].apply(lambda x: os.path.basename(str(x)))




    # column name sanitize
    pred_df.columns = pred_df.columns.str.strip()

    # find columns robustly (혹시 class 컬럼명이 살짝 다를 때도 대비)
    col_lut = {c.lower(): c for c in pred_df.columns}

    img_col = col_lut.get("image_name", None)
    cls_col = col_lut.get("class", None) or col_lut.get("cls", None) or col_lut.get("label", None)
    rle_col = col_lut.get("rle", None)

    if img_col is None or cls_col is None or rle_col is None:
        raise ValueError(
            f"pred csv columns must include image_name/class/rle (or cls/label). "
            f"Got columns: {list(pred_df.columns)}"
        )

    pred_map = {}
    for _, row in pred_df[[img_col, cls_col, rle_col]].iterrows():
        img = os.path.basename(str(row[img_col]))
        cls = str(row[cls_col])
        rle = row[rle_col]
        pred_map[(img, cls)] = rle

    # Per-image per-class dice results
    rows = []

    #accumulators for pixel-level TP/FP/FN (at out_size resolution)
    tp_sum = {c: 0 for c in CLASSES}
    fp_sum = {c: 0 for c in CLASSES}
    fn_sum = {c: 0 for c in CLASSES}

    for item in tqdm(val_items, desc="Computing DICE"):
        image_rel = item["image_rel"]
        label_rel = item["label_rel"]
        image_name = item["image_name"]

        img_path = os.path.join(image_root, image_rel)
        json_path = os.path.join(label_root, label_rel)

        # Read image to get original H,W for coordinate scaling
        img = cv2.imread(img_path)
        if img is None:
            # If missing image, just mark all NaN
            row = {"image_name": image_name}
            for c in CLASSES:
                row[c] = np.nan
            row["mean_dice"] = np.nan
            rows.append(row)
            continue

        img_h, img_w = img.shape[:2]

        # GT masks at (out_size,out_size)
        gt_masks = load_gt_masks_from_json(
            json_path=json_path,
            out_h=out_size,
            out_w=out_size,
            img_h=img_h,
            img_w=img_w,
        )

        # Compute per-class dice
        row = {"image_name": image_name}
        dices = []
        for c in CLASSES:
            rle = pred_map.get((image_name, c), None)
            pred_mask = decode_rle_to_mask(rle, out_size, out_size)
            gt_mask = gt_masks[c]
            
            #accumulate pixel-level TP/FP/FN
            _tp = int(np.logical_and(pred_mask, gt_mask).sum())
            _ps = int(pred_mask.sum())
            _gs = int(gt_mask.sum())
            tp_sum[c] += _tp
            fp_sum[c] += (_ps - _tp)
            fn_sum[c] += (_gs - _tp)


            d = dice_score(pred_mask, gt_mask)
            row[c] = d
            dices.append(d)

        row["mean_dice"] = float(np.mean(dices))
        rows.append(row)

    res_df = pd.DataFrame(rows)

    # Class-wise mean dice
    class_means = res_df[CLASSES].mean(axis=0, skipna=True).sort_values(ascending=False)
    overall_mean = float(res_df[CLASSES].values.mean())







    print("\n========== DICE Summary ==========")
    print(f"Overall mean DICE (all images × all classes): {overall_mean:.6f}\n")

    print("[Class-wise mean DICE]")
    print(f"  {'class':12s}  {'dice':>9s}  {'P':>7s}  {'R':>7s}  {'FP%':>7s}  {'FN%':>7s}")
    eps = 1e-9
    for c, v in class_means.items():
        tp = tp_sum[c]
        fp = fp_sum[c]
        fn = fn_sum[c]

        precision = tp / (tp + fp + eps)
        recall    = tp / (tp + fn + eps)
        fp_rate   = fp / (tp + fp + eps)
        fn_rate   = fn / (tp + fn + eps)

        print(
            f"  {c:12s}  {float(v):9.6f}  "
            f"{precision:7.3f}  {recall:7.3f}  "
            f"{fp_rate*100:6.2f}%  {fn_rate*100:6.2f}%"
        )

    # Worst images by mean_dice
    worst_df = res_df.sort_values("mean_dice", ascending=True).head(worst_k)

    print(f"\n[Worst {worst_k} images by mean_dice]")
    for r in worst_df.itertuples(index=False):
        img_name = r.image_name
        mean_d = float(r.mean_dice)
        print(f"  {img_name}: mean_dice={mean_d:.6f}")

        # 분석: 이 이미지에서 DICE가 낮은 클래스 Top-N
        s = res_df.loc[res_df["image_name"] == img_name, CLASSES].iloc[0].astype(float)
        lowest = s.sort_values(ascending=True).head(worst_class_k)

        # 너무 길어지지 않게 한 줄 요약 + 다음 줄들로 상세
        print(f"    - lowest {worst_class_k} classes:")
        for cls, v in lowest.items():
            print(f"      * {cls:12s}: {float(v):.6f}")

    # Save logs
    log_dir = "./experiments/logs"
    os.makedirs(log_dir, exist_ok=True)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.splitext(os.path.basename(pred_csv))[0]

    log_csv = os.path.join(log_dir, f"dice_per_image_{base}_{split_name}_{stamp}.csv")
    log_txt = os.path.join(log_dir, f"dice_summary_{base}_{split_name}_{stamp}.txt")

    # Per-image per-class dice CSV (requested)
    res_df.to_csv(log_csv, index=False)

    # Summary txt
    with open(log_txt, "w", encoding="utf-8") as f:
        f.write("========== DICE Summary ==========\n")
        f.write(f"pred_csv: {pred_csv}\n")
        f.write(f"split_csv: {split_csv}\n")
        f.write(f"split_name: {split_name}\n")
        f.write(f"output_size: {out_size}\n")
        f.write(f"Overall mean DICE: {overall_mean:.6f}\n\n")

        f.write(f"\n[Worst {worst_k} images by mean_dice]\n")
        for r in worst_df.itertuples(index=False):
            img_name = r.image_name
            mean_d = float(r.mean_dice)
            f.write(f"  {img_name}: mean_dice={mean_d:.6f}\n")

            s = res_df.loc[res_df["image_name"] == img_name, CLASSES].iloc[0].astype(float)
            lowest = s.sort_values(ascending=True).head(worst_class_k)

            f.write(f"    - lowest {worst_class_k} classes:\n")
            for cls, v in lowest.items():
                f.write(f"      * {cls:12s}: {float(v):.6f}\n")

        f.write(f"\n[Worst {worst_k} images by mean_dice]\n")
        for r in worst_df.itertuples(index=False):
            f.write(f"  {r.image_name}: mean_dice={r.mean_dice:.6f}\n")

    print("\n========== Logs saved ==========")
    print(f"- Per-image per-class DICE CSV: {log_csv}")
    print(f"- Summary TXT:                {log_txt}")


if __name__ == "__main__":
    main()
