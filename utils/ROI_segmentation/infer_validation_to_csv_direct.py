##############################
# Direct inference on validation set -> pred CSV (별도의 logitmap 저장안함. 그냥 바로 CSV파일로)
# ROI bbox source: base prediction (NOT GT)
#
# + [DEBUG] Save predicted ROI bboxes drawn on validation images
#
# - Base model produces logits on full image
# - ROI bbox is computed from base prediction (subset union) on a small grid for speed
# - ROI models run on cropped regions (variable size) with pad batching
# - ROI logits are pasted back to the full canvas and added to base logits (subset channels only)
# - Finally generate RLE CSV: ["image_name","class","rle"]
##############################

import os
import argparse
from typing import List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from omegaconf import OmegaConf
import utils.preprocessing as Pre

# -----------------------------
# Reuse ROI utilities (actively reused)
# -----------------------------
try:
    from utils.ROI_segmentation.roi import BBox, default_roi_groups, _expand_and_clip_bbox
except Exception:
    from roi import BBox, default_roi_groups, _expand_and_clip_bbox


# -----------------------------
# Constants (classes)
# -----------------------------
CLASSES = [
    'finger-1', 'finger-2', 'finger-3', 'finger-4', 'finger-5',
    'finger-6', 'finger-7', 'finger-8', 'finger-9', 'finger-10',
    'finger-11', 'finger-12', 'finger-13', 'finger-14', 'finger-15',
    'finger-16', 'finger-17', 'finger-18', 'finger-19', 'Trapezium',
    'Trapezoid', 'Capitate', 'Hamate', 'Scaphoid', 'Lunate',
    'Triquetrum', 'Pisiform', 'Radius', 'Ulna',
]
CLASS2IND = {v: i for i, v in enumerate(CLASSES)}
IND2CLASS = {i: v for v, i in CLASS2IND.items()}

ROI_GROUPS = default_roi_groups()  # {"finger": [...], "carpal": [...]}
FINGER_INDS = torch.tensor([CLASS2IND[c] for c in ROI_GROUPS["finger"]], dtype=torch.long)
CARPAL_INDS = torch.tensor([CLASS2IND[c] for c in ROI_GROUPS["carpal"]], dtype=torch.long)


# -----------------------------
# Args / Config
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to yaml config")

    # output
    p.add_argument("--out_csv", type=str, required=True, help="output CSV path")

    # ensemble knobs
    p.add_argument("--use_finger", action="store_true", help="use finger ROI model")
    p.add_argument("--use_carpel", action="store_true", help="use carpel ROI model")
    p.add_argument("--alpha_finger", type=float, default=0.7, help="additive scale for finger ROI logits")
    p.add_argument("--alpha_carpel", type=float, default=0.7, help="additive scale for carpel ROI logits")

    # ROI bbox from base pred (speed + robustness)
    p.add_argument("--roi_bbox_size", type=int, default=512,
                   help="compute ROI bbox on this square size (smaller = faster). ex) 256/512")
    p.add_argument("--roi_thr", type=float, default=0.30,
                   help="threshold for ROI bbox extraction from base prob (usually <= final thr)")
    p.add_argument("--roi_margin_px", type=int, default=5,
                   help="extra margin (in roi_bbox_size pixels) around bbox")
    p.add_argument("--roi_min_area", type=int, default=200,
                   help="if union mask area < this, treat ROI as absent")
    p.add_argument("--roi_min_size", type=int, default=16,
                   help="minimum bbox size (in roi_bbox_size pixels)")

    # optional checkpoint overrides
    p.add_argument("--base_ckpt", type=str, default=None, help="override base checkpoint path")
    p.add_argument("--finger_ckpt", type=str, default=None, help="override finger ROI checkpoint path")
    p.add_argument("--carpel_ckpt", type=str, default=None, help="override carpel ROI checkpoint path")

    # perf
    p.add_argument("--amp", action="store_true", help="use autocast fp16 for faster inference")
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu (cpu not recommended)")

    # [DEBUG] bbox visualization
    p.add_argument("--bbox_vis_dir", type=str, default=None,
                   help="if set, save images with predicted ROI bboxes drawn")
    p.add_argument("--bbox_vis_max", type=int, default=50,
                   help="max number of images to save")
    p.add_argument("--bbox_vis_only_present", action="store_true",
                   help="save only if any ROI bbox is present (finger or carpel)")

    return p.parse_args()


def load_cfg(path: str):
    cfg = OmegaConf.load(path)
    OmegaConf.resolve(cfg)
    return cfg


# -----------------------------
# RLE Utils
# -----------------------------
def encode_mask_to_rle(mask: np.ndarray) -> str:
    """
    mask: (H, W) binary numpy array {0,1}
    """
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


# -----------------------------
# Split loader (same as your current script)
# -----------------------------
def load_val_list_from_split_dir(split_dir: str, fold: int):
    split_csv = os.path.join(split_dir, f"split_fold{fold}.csv")
    if not os.path.isfile(split_csv):
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")

    split_df = pd.read_csv(split_csv)

    required_cols = {"split", "image_rel"}
    missing = required_cols - set(split_df.columns)
    if missing:
        raise ValueError(f"Missing columns in {split_csv}: {missing}. columns={list(split_df.columns)}")

    valid_df = split_df[split_df["split"] == "valid"].reset_index(drop=True)
    valid_images = valid_df["image_rel"].astype(str).tolist()

    if len(valid_images) == 0:
        raise ValueError(f"Valid split is empty in {split_csv}")

    print(f"[Split] Using: {split_csv} (valid images: {len(valid_images)})")
    return valid_images


# -----------------------------
# Dataset: return both
# - base input tensor (after preprocess)
# - raw image (float HWC) for ROI crop & bbox vis
# -----------------------------
class XRayValDatasetWithRaw(Dataset):
    def __init__(self, image_root: str, filenames, base_tf=None):
        self.image_root = image_root
        self.filenames = np.array(sorted(filenames))
        self.base_tf = base_tf

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        rel = str(self.filenames[idx])
        path = os.path.join(self.image_root, rel)

        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found or unreadable: {path}")

        H, W = img.shape[:2]
        img_f = img.astype(np.float32) / 255.0  # raw float for ROI crop / bbox vis

        # Base preprocess (Albumentations)
        if self.base_tf is not None:
            out = self.base_tf(image=img_f)
            img_base = out["image"]
        else:
            img_base = img_f

        # To tensor CHW
        img_base = torch.from_numpy(img_base.transpose(2, 0, 1)).float()

        return img_base, img_f, rel, (H, W)


def collate_fn(batch):
    imgs_base, imgs_raw, rels, hws = zip(*batch)
    imgs_base = torch.stack(list(imgs_base), dim=0)
    return imgs_base, list(imgs_raw), list(rels), list(hws)


# -----------------------------
# Model load helper (same style)
# -----------------------------
def load_model_from_ckpt(ckpt_path: str, device: torch.device):
    loaded = torch.load(ckpt_path, map_location=device)

    # Case 1) Entire model was saved
    if isinstance(loaded, torch.nn.Module):
        return loaded.to(device)

    # Case 2) dict with "model" as nn.Module
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], torch.nn.Module):
        return loaded["model"].to(device)

    # state_dict-only not supported here without model definition
    if isinstance(loaded, dict) and ("state_dict" in loaded or "model_state_dict" in loaded):
        raise ValueError(
            "Checkpoint looks like state_dict 형태입니다.\n"
            "이 스크립트는 torch.save(model, ...) 형태(모델 전체 저장)를 기준으로 작성되었습니다.\n"
            "state_dict 저장이라면, 모델 생성 코드 + load_state_dict 로직을 추가해야 합니다."
        )

    raise ValueError(f"Unsupported checkpoint object: {type(loaded)}")


def run_model_get_logits(model, x: torch.Tensor) -> torch.Tensor:
    """
    Normalize different model outputs to logits tensor [B,C,H,W].
    """
    out = model(x)
    if isinstance(out, dict):
        out = out.get("out", next(iter(out.values())))
    elif isinstance(out, (list, tuple)):
        out = out[0]
    return out


# -----------------------------
# ROI bbox from base prediction (reuse roi.py's _expand_and_clip_bbox)
# -----------------------------
def bbox_from_union_mask(
    union_mask: np.ndarray,  # (S,S) uint8/bool
    S: int,
    margin_px: int,
    min_area: int,
    min_size: int,
) -> BBox:
    """
    Build bbox on SxS grid coords, then expand+clip using roi.py helper.
    """
    ys, xs = np.where(union_mask > 0)
    if xs.size == 0:
        return BBox(0, 0, S, S, present=False)

    if int(xs.size) < int(min_area):
        return BBox(0, 0, S, S, present=False)

    min_x = float(xs.min())
    max_x = float(xs.max())
    min_y = float(ys.min())
    max_y = float(ys.max())

    x1, y1, x2, y2 = _expand_and_clip_bbox(
        min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y,
        img_w=int(S), img_h=int(S),
        margin_ratio=0.0,
        margin_px=int(margin_px),
        min_size=int(min_size),
    )
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2, present=True)


def scale_bbox_xyxy(
    bbox: BBox,
    src_w: int, src_h: int,
    dst_w: int, dst_h: int,
) -> Tuple[int, int, int, int]:
    """
    Scale bbox coordinates from (src_w,src_h) -> (dst_w,dst_h).
    """
    if not bbox.present:
        return (0, 0, dst_w, dst_h)

    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)

    x1 = int(round(bbox.x1 * sx))
    y1 = int(round(bbox.y1 * sy))
    x2 = int(round(bbox.x2 * sx))
    y2 = int(round(bbox.y2 * sy))

    x1 = max(0, min(x1, dst_w - 1))
    y1 = max(0, min(y1, dst_h - 1))
    x2 = max(x1 + 1, min(x2, dst_w))
    y2 = max(y1 + 1, min(y2, dst_h))
    return (x1, y1, x2, y2)


def pad_images_to_max(
    batch_imgs: List[torch.Tensor],
    pad_value: float = 0.0
) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    """
    Pad variable-size CHW images to (Hmax,Wmax) within the batch.
    Returns:
      imgs_padded: (B,3,Hmax,Wmax)
      sizes: list[(H,W)] original sizes
    """
    sizes = [(int(t.shape[-2]), int(t.shape[-1])) for t in batch_imgs]
    max_h = max(h for h, _ in sizes)
    max_w = max(w for _, w in sizes)

    out = []
    for t, (h, w) in zip(batch_imgs, sizes):
        pad_h = max_h - h
        pad_w = max_w - w
        out.append(F.pad(t, (0, pad_w, 0, pad_h), value=float(pad_value)))
    return torch.stack(out, dim=0), sizes


# -----------------------------
# Main inference (direct CSV + bbox vis)
# -----------------------------
@torch.no_grad()
def infer_direct_to_csv(
    base_model: nn.Module,
    finger_model: Optional[nn.Module],
    carpel_model: Optional[nn.Module],
    loader: DataLoader,
    base_tf,
    finger_tf,
    carpel_tf,
    output_size: int,
    final_thr: float,
    roi_bbox_size: int,
    roi_thr: float,
    roi_margin_px: int,
    roi_min_area: int,
    roi_min_size: int,
    use_finger: bool,
    use_carpel: bool,
    alpha_finger: float,
    alpha_carpel: float,
    amp: bool,
    device: torch.device,
    bbox_vis_dir: Optional[str] = None,
    bbox_vis_max: int = 50,
    bbox_vis_only_present: bool = False,
) -> pd.DataFrame:

    base_model.eval()
    if use_finger:
        if finger_model is None:
            raise ValueError("use_finger=True but finger_model is None")
        finger_model.eval()
    if use_carpel:
        if carpel_model is None:
            raise ValueError("use_carpel=True but carpel_model is None")
        carpel_model.eval()

    rles: List[str] = []
    classes: List[str] = []
    image_names: List[str] = []

    # bbox visualization state
    vis_count = 0
    if bbox_vis_dir is not None:
        os.makedirs(bbox_vis_dir, exist_ok=True)

    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" else torch.cpu.amp.autocast

    for imgs_base, imgs_raw, rels, hws in tqdm(loader, total=len(loader)):
        imgs_base = imgs_base.to(device, non_blocking=True)

        # ---------------------------------------------------------
        # 1) Base forward
        # ---------------------------------------------------------
        with autocast_ctx(enabled=bool(amp)):
            base_logits = run_model_get_logits(base_model, imgs_base)  # (B,C,h,w)

        # For ROI bbox extraction, use a smaller grid for speed
        base_logits_bbox = F.interpolate(
            base_logits, size=(roi_bbox_size, roi_bbox_size),
            mode="bilinear", align_corners=False
        )
        base_prob_bbox = torch.sigmoid(base_logits_bbox)  # (B,C,S,S)

        # For final output + RLE, use output_size (e.g., 2048)
        base_logits_full = F.interpolate(
            base_logits, size=(output_size, output_size),
            mode="bilinear", align_corners=False
        )

        B = base_logits_full.size(0)

        # ---------------------------------------------------------
        # 2) Compute ROI bboxes from base prediction (per sample)
        #    NOTE: Also compute bboxes if bbox_vis_dir is set (even if ROI models are not used)
        # ---------------------------------------------------------
        need_finger_bbox = bool(use_finger) or (bbox_vis_dir is not None)
        need_carpel_bbox = bool(use_carpel) or (bbox_vis_dir is not None)

        finger_bboxes_orig: List[Optional[Tuple[bool, Tuple[int, int, int, int]]]] = [None] * B
        carpel_bboxes_orig: List[Optional[Tuple[bool, Tuple[int, int, int, int]]]] = [None] * B

        if need_finger_bbox:
            union = base_prob_bbox.index_select(1, FINGER_INDS.to(device)).amax(dim=1) > float(roi_thr)
            union_np = union.detach().cpu().numpy().astype(np.uint8)

            for i in range(B):
                S = int(roi_bbox_size)
                bbox_s = bbox_from_union_mask(
                    union_mask=union_np[i],
                    S=S,
                    margin_px=int(roi_margin_px),
                    min_area=int(roi_min_area),
                    min_size=int(roi_min_size),
                )
                H, W = hws[i]
                x1, y1, x2, y2 = scale_bbox_xyxy(bbox_s, src_w=S, src_h=S, dst_w=W, dst_h=H)
                finger_bboxes_orig[i] = (bool(bbox_s.present), (x1, y1, x2, y2))

        if need_carpel_bbox:
            union = base_prob_bbox.index_select(1, CARPAL_INDS.to(device)).amax(dim=1) > float(roi_thr)
            union_np = union.detach().cpu().numpy().astype(np.uint8)

            for i in range(B):
                S = int(roi_bbox_size)
                bbox_s = bbox_from_union_mask(
                    union_mask=union_np[i],
                    S=S,
                    margin_px=int(roi_margin_px),
                    min_area=int(roi_min_area),
                    min_size=int(roi_min_size),
                )
                H, W = hws[i]
                x1, y1, x2, y2 = scale_bbox_xyxy(bbox_s, src_w=S, src_h=S, dst_w=W, dst_h=H)
                carpel_bboxes_orig[i] = (bool(bbox_s.present), (x1, y1, x2, y2))

        # ---------------------------------------------------------
        # [DEBUG] Save bbox visualization images (pred-ROI)
        # ---------------------------------------------------------
        if bbox_vis_dir is not None and vis_count < int(bbox_vis_max):
            for i in range(B):
                if vis_count >= int(bbox_vis_max):
                    break

                # raw float HWC -> uint8 BGR for drawing
                vis = (np.clip(imgs_raw[i] * 255.0, 0, 255)).astype(np.uint8).copy()
                any_present = False

                # finger bbox: RED (BGR: 0,0,255)
                if finger_bboxes_orig[i] is not None:
                    pres, (x1, y1, x2, y2) = finger_bboxes_orig[i]
                    if pres:
                        any_present = True
                        cv2.rectangle(vis, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), 2)
                        cv2.putText(
                            vis,
                            f"finger ({x1},{y1})-({x2},{y2})",
                            (max(0, x1), max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )

                # carpel bbox: BLUE (BGR: 255,0,0)
                if carpel_bboxes_orig[i] is not None:
                    pres, (x1, y1, x2, y2) = carpel_bboxes_orig[i]
                    if pres:
                        any_present = True
                        cv2.rectangle(vis, (x1, y1), (x2 - 1, y2 - 1), (255, 0, 0), 2)
                        cv2.putText(
                            vis,
                            f"carpel ({x1},{y1})-({x2},{y2})",
                            (max(0, x1), max(40, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 0, 0),
                            2,
                            cv2.LINE_AA,
                        )

                if bool(bbox_vis_only_present) and (not any_present):
                    continue

                base_name = os.path.basename(rels[i])
                stem, _ = os.path.splitext(base_name)
                out_path = os.path.join(bbox_vis_dir, f"{stem}_predroi_bbox.jpg")
                cv2.imwrite(out_path, vis)
                vis_count += 1

        # ---------------------------------------------------------
        # 3) Finger ROI forward -> paste-back -> add to base logits
        # ---------------------------------------------------------
        if use_finger and float(alpha_finger) != 0.0:
            crops: List[torch.Tensor] = []
            metas: List[Tuple[int, Tuple[int, int, int, int], Tuple[int, int]]] = []  # (present, bbox_orig, (H,W))

            for i in range(B):
                pres, bbox = finger_bboxes_orig[i] if finger_bboxes_orig[i] is not None else (False, (0, 0, 1, 1))
                H, W = hws[i]
                if not pres:
                    crops.append(torch.zeros(3, 1, 1, dtype=torch.float32))
                    metas.append((0, (0, 0, 1, 1), (H, W)))
                    continue

                x1, y1, x2, y2 = bbox
                crop = imgs_raw[i][y1:y2, x1:x2, :]  # raw float HWC

                out = finger_tf(image=crop) if finger_tf is not None else {"image": crop}
                crop_p = out["image"]
                crop_t = torch.from_numpy(crop_p.transpose(2, 0, 1)).float()

                crops.append(crop_t)
                metas.append((1, (x1, y1, x2, y2), (H, W)))

            crops_pad, sizes = pad_images_to_max(crops, pad_value=0.0)
            crops_pad = crops_pad.to(device, non_blocking=True)

            with autocast_ctx(enabled=bool(amp)):
                roi_logits = run_model_get_logits(finger_model, crops_pad)  # (B,C,Hpad,Wpad)

            for i in range(B):
                present, bbox_orig, (H, W) = metas[i]
                if present == 0:
                    continue

                oh, ow = sizes[i]
                roi_i = roi_logits[i:i+1, :, :oh, :ow]  # (1,C,oh,ow)

                x1o, y1o, x2o, y2o = bbox_orig
                X1 = int(round(x1o * output_size / float(W)))
                X2 = int(round(x2o * output_size / float(W)))
                Y1 = int(round(y1o * output_size / float(H)))
                Y2 = int(round(y2o * output_size / float(H)))

                X1 = max(0, min(X1, output_size - 1))
                Y1 = max(0, min(Y1, output_size - 1))
                X2 = max(X1 + 1, min(X2, output_size))
                Y2 = max(Y1 + 1, min(Y2, output_size))

                roi_rs = F.interpolate(roi_i, size=(Y2 - Y1, X2 - X1),
                                       mode="bilinear", align_corners=False)  # (1,C,hh,ww)

                sub = FINGER_INDS.to(device)
                base_patch = base_logits_full[i, sub, Y1:Y2, X1:X2]
                roi_patch  = roi_rs[0, sub, :, :]

                a = float(alpha_finger)

                # gate: ROI가 자신있는 픽셀만 반영
                roi_conf = torch.sigmoid(roi_patch).amax(dim=0, keepdim=True)   # (1,h,w)
                gate = (roi_conf > 0.25).to(dtype=base_patch.dtype)  # 0.25~0.45 튜닝

                # residual update (base 보호)
                update = (roi_patch - base_patch) * gate * base_patch.new_tensor(float(a))

                # (선택) 폭주 방지: update clip
                update = update.clamp(base_patch.new_tensor(-2.0), base_patch.new_tensor(2.0))

                base_logits_full[i, sub, Y1:Y2, X1:X2] = base_patch + update

        # ---------------------------------------------------------
        # 4) Carpel ROI forward -> paste-back -> add to base logits
        # ---------------------------------------------------------
        if use_carpel and float(alpha_carpel) != 0.0:
            crops = []
            metas = []

            for i in range(B):
                pres, bbox = carpel_bboxes_orig[i] if carpel_bboxes_orig[i] is not None else (False, (0, 0, 1, 1))
                H, W = hws[i]
                if not pres:
                    crops.append(torch.zeros(3, 1, 1, dtype=torch.float32))
                    metas.append((0, (0, 0, 1, 1), (H, W)))
                    continue

                x1, y1, x2, y2 = bbox
                crop = imgs_raw[i][y1:y2, x1:x2, :]  # raw float HWC

                out = carpel_tf(image=crop) if carpel_tf is not None else {"image": crop}
                crop_p = out["image"]
                crop_t = torch.from_numpy(crop_p.transpose(2, 0, 1)).float()

                crops.append(crop_t)
                metas.append((1, (x1, y1, x2, y2), (H, W)))

            crops_pad, sizes = pad_images_to_max(crops, pad_value=0.0)
            crops_pad = crops_pad.to(device, non_blocking=True)

            with autocast_ctx(enabled=bool(amp)):
                roi_logits = run_model_get_logits(carpel_model, crops_pad)

            for i in range(B):
                present, bbox_orig, (H, W) = metas[i]
                if present == 0:
                    continue

                oh, ow = sizes[i]
                roi_i = roi_logits[i:i+1, :, :oh, :ow]

                x1o, y1o, x2o, y2o = bbox_orig
                X1 = int(round(x1o * output_size / float(W)))
                X2 = int(round(x2o * output_size / float(W)))
                Y1 = int(round(y1o * output_size / float(H)))
                Y2 = int(round(y2o * output_size / float(H)))

                X1 = max(0, min(X1, output_size - 1))
                Y1 = max(0, min(Y1, output_size - 1))
                X2 = max(X1 + 1, min(X2, output_size))
                Y2 = max(Y1 + 1, min(Y2, output_size))

                roi_rs = F.interpolate(roi_i, size=(Y2 - Y1, X2 - X1),
                                       mode="bilinear", align_corners=False)

                sub = CARPAL_INDS.to(device)
                base_patch = base_logits_full[i, sub, Y1:Y2, X1:X2]
                roi_patch  = roi_rs[0, sub, :, :]

                a = float(alpha_carpel)

                roi_conf = torch.sigmoid(roi_patch).amax(dim=0, keepdim=True)
                gate = (roi_conf > 0.25).to(dtype=base_patch.dtype)

                update = (roi_patch - base_patch) * gate * base_patch.new_tensor(float(a))
                update = update.clamp(base_patch.new_tensor(-2.0), base_patch.new_tensor(2.0))

                base_logits_full[i, sub, Y1:Y2, X1:X2] = base_patch + update

        # ---------------------------------------------------------
        # 5) Final -> threshold -> RLE -> CSV rows
        # ---------------------------------------------------------
        probs = torch.sigmoid(base_logits_full)
        preds = (probs > float(final_thr)).detach().cpu().numpy().astype(np.uint8)  # (B,C,H,W)

        for pred, rel in zip(preds, rels):
            img_name = os.path.basename(rel)
            for c, segm in enumerate(pred):
                rles.append(encode_mask_to_rle(segm))
                classes.append(IND2CLASS[c])
                image_names.append(img_name)

    return pd.DataFrame({"image_name": image_names, "class": classes, "rle": rles})


# -----------------------------
# Main
# -----------------------------
def main():
    args = parse_args()
    cfg = load_cfg(args.config)

    # paths from yaml
    split_dir = cfg.data.split_dir
    fold = int(cfg.data.fold)
    image_root = cfg.data.image_root

    infer_cfg = cfg.infer
    batch_size = int(infer_cfg.batch_size)
    num_workers = int(infer_cfg.num_workers)
    final_thr = float(infer_cfg.thr)
    input_size = int(infer_cfg.input_size)
    output_size = int(infer_cfg.output_size)

    # preprocess
    base_tf = Pre.build_preprocess(name=cfg.preprocess.name, input_size=input_size)

    # ROI preprocess (reuse base by default; override if roi_cfg exists)
    finger_tf = base_tf
    carpel_tf = base_tf
    if hasattr(cfg, "finger_roi_cfg") and hasattr(cfg.finger_roi_cfg, "preprocess"):
        finger_tf = Pre.build_preprocess(name=cfg.finger_roi_cfg.preprocess.name, input_size=input_size)
    if hasattr(cfg, "carpel_roi_cfg") and hasattr(cfg.carpel_roi_cfg, "preprocess"):
        carpel_tf = Pre.build_preprocess(name=cfg.carpel_roi_cfg.preprocess.name, input_size=input_size)

    # device
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    device = torch.device(args.device)

    # val files
    val_files = load_val_list_from_split_dir(split_dir, fold)

    # dataset/loader
    ds = XRayValDatasetWithRaw(image_root=image_root, filenames=val_files, base_tf=base_tf)
    loader = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )

    # checkpoints
    base_ckpt = args.base_ckpt if args.base_ckpt is not None else os.path.join("checkpoints", f"{cfg.exp.name}.pth")
    if not os.path.isfile(base_ckpt):
        raise FileNotFoundError(f"Base checkpoint not found: {base_ckpt}")

    print(f"[Load] base_ckpt={base_ckpt}")
    base_model = load_model_from_ckpt(base_ckpt, device).to(device)

    finger_model = None
    carpel_model = None

    if args.use_finger:
        finger_ckpt = args.finger_ckpt if args.finger_ckpt is not None else os.path.join("checkpoints", f"{cfg.exp.name}_finger.pth")
        if not os.path.isfile(finger_ckpt):
            raise FileNotFoundError(f"Finger ROI checkpoint not found: {finger_ckpt}")
        print(f"[Load] finger_ckpt={finger_ckpt}")
        finger_model = load_model_from_ckpt(finger_ckpt, device).to(device)

    if args.use_carpel:
        carpel_ckpt = args.carpel_ckpt if args.carpel_ckpt is not None else os.path.join("checkpoints", f"{cfg.exp.name}_carpel.pth")
        if not os.path.isfile(carpel_ckpt):
            raise FileNotFoundError(f"Carpel ROI checkpoint not found: {carpel_ckpt}")
        print(f"[Load] carpel_ckpt={carpel_ckpt}")
        carpel_model = load_model_from_ckpt(carpel_ckpt, device).to(device)

    # infer
    df = infer_direct_to_csv(
        base_model=base_model,
        finger_model=finger_model,
        carpel_model=carpel_model,
        loader=loader,
        base_tf=base_tf,
        finger_tf=finger_tf,
        carpel_tf=carpel_tf,
        output_size=output_size,
        final_thr=final_thr,
        roi_bbox_size=int(args.roi_bbox_size),
        roi_thr=float(args.roi_thr),
        roi_margin_px=int(args.roi_margin_px),
        roi_min_area=int(args.roi_min_area),
        roi_min_size=int(args.roi_min_size),
        use_finger=bool(args.use_finger),
        use_carpel=bool(args.use_carpel),
        alpha_finger=float(args.alpha_finger),
        alpha_carpel=float(args.alpha_carpel),
        amp=bool(args.amp),
        device=device,
        bbox_vis_dir=args.bbox_vis_dir,
        bbox_vis_max=int(args.bbox_vis_max),
        bbox_vis_only_present=bool(args.bbox_vis_only_present),
    )

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[DONE] {args.out_csv} 생성완료")


if __name__ == "__main__":
    main()
