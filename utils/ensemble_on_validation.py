from __future__ import annotations

import os
import argparse
import importlib
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from collections import OrderedDict

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
from omegaconf import OmegaConf

import utils.preprocessing as Pre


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

FINGER_SUBSET = ['finger-1', 'finger-2', 'finger-4', 'finger-5', 'finger-8', 'finger-9', 'finger-12', 'finger-13', 'finger-16', 'finger-17']
CARPEL_SUBSET = ['Trapezium', 'Trapezoid', 'Capitate', 'Hamate', 'Scaphoid', 'Lunate', 'Triquetrum', 'Pisiform']


# -----------------------------
# Args / Config
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to ensemble yaml config")
    p.add_argument("--bbox_vis", action="store_true", help="enable bbox visualization saving")
    return p.parse_args()


def load_cfg(path: str):
    cfg = OmegaConf.load(path)
    OmegaConf.resolve(cfg)
    return cfg


# -----------------------------
# RLE Utils
# -----------------------------
def encode_mask_to_rle(mask: np.ndarray) -> str:
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


# -----------------------------
# Split loader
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
# Dataset (RAW only)
# -----------------------------
# 이미지 resize하지 않고 원본raw 이미지 & 원본 크기H,W을 그대로 반환
# (앙상블하는 모델 단위로 전처리 수행하기 위해)
class XRayValDatasetRaw(Dataset):
    """
    return:
      - img_raw: 원본 float32 numpy (H0,W0,3)
      - rel: image_rel
      - (h0,w0): 원본 크기
    """
    def __init__(self, image_root: str, filenames):
        self.image_root = image_root
        self.filenames = np.array(list(filenames))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        rel = str(self.filenames[idx])
        path = os.path.join(self.image_root, rel)

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Image not found or unreadable: {path}")

        img = img.astype(np.float32) / 255.0
        h0, w0 = img.shape[:2]
        return img, rel, (h0, w0)


def collate_fn_raw(batch):
    imgs_raw = [b[0] for b in batch]
    rels = [b[1] for b in batch]
    hws = [b[2] for b in batch]
    return imgs_raw, rels, hws


# -----------------------------
# Model build + checkpoint load (state_dict 지원)
# -----------------------------
def build_model_from_cfg(cfg_model) -> nn.Module:
    """
    학습 때와 동일한 방식으로 모델을 생성해야 함.
    - src/models/<cfg_model.name>.py 안에 build_model(num_classes, pretrained, **kwargs) 존재 가정
    - cfg_model 에는 최소한 name 이 있어야 함
    - 그 외 필드는 build_model(**kwargs)로 그대로 전달
    """
    model_name = str(cfg_model.name)
    num_classes = len(CLASSES)

    module = importlib.import_module(f"src.models.{model_name}")
    if not hasattr(module, "build_model"):
        raise AttributeError(
            f"src/models/{model_name}.py must define build_model(num_classes, pretrained, **kwargs)"
        )

    # OmegaConf / dict 모두 대응
    # 주의: ensemble 설정에서 모델 build와 무관한 키들은 제외
    IGNORE_KEYS = {"name", "ckpt", "input_size", "preprocess", "preprocess_name", "load_mode"}

    kwargs = {}
    if hasattr(cfg_model, "items"):
        for k, v in cfg_model.items():
            if k in IGNORE_KEYS:
                continue
            kwargs[k] = v
    else:
        # fallback: object with attributes
        for k in dir(cfg_model):
            if k.startswith("_") or k == "name":
                continue
            kwargs[k] = getattr(cfg_model, k)

    # build_model signature는 각 모델 파일에서 책임
    # 대부분 구현이 build_model(num_classes, pretrained, **kwargs)를 기대하므로
    # cfg_model에 pretrained가 없으면 기본값 False로라도 항상 넣어준다.
    if "pretrained" not in kwargs:
        kwargs["pretrained"] = bool(getattr(cfg_model, "pretrained", False))

    return module.build_model(num_classes=num_classes, **kwargs)


def _extract_state_dict(loaded):
    """
    지원:
      - {"state_dict": ...}
      - {"model_state_dict": ...}
      - dict 자체가 state_dict (키=파라미터명, 값=tensor)
      - (호환) 모델 객체 저장
    """
    if isinstance(loaded, dict):
        if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
            return loaded["state_dict"]
        if "model_state_dict" in loaded and isinstance(loaded["model_state_dict"], dict):
            return loaded["model_state_dict"]
        if len(loaded) > 0 and all(torch.is_tensor(v) for v in loaded.values()):
            return loaded
    return None


def _strip_prefix(sd, prefix: str):
    keys = list(sd.keys())
    if keys and all(k.startswith(prefix) for k in keys):
        out = OrderedDict()
        for k, v in sd.items():
            out[k[len(prefix):]] = v
        return out
    return sd


def _count_prefix(sd, prefix: str) -> int:
    return sum(1 for k in sd.keys() if k.startswith(prefix))


def _maybe_strip_prefix(sd, prefix: str, ratio_thr: float = 0.8):
    """
    keys 중 prefix로 시작하는 비율이 ratio_thr 이상이면 prefix를 strip.
    (all(...) 조건보다 현실적인 방식)
    """
    keys = list(sd.keys())
    if not keys:
        return sd
    n = len(keys)
    c = _count_prefix(sd, prefix)
    if c / n >= ratio_thr:
        out = OrderedDict()
        for k, v in sd.items():
            if k.startswith(prefix):
                out[k[len(prefix):]] = v
            else:
                out[k] = v
        return out
    return sd


def _maybe_add_prefix(sd, prefix: str):
    out = OrderedDict()
    for k, v in sd.items():
        out[prefix + k] = v
    return out


def remap_state_dict_to_model(sd, model):
    """
    checkpoint state_dict key를 현재 model.state_dict() key에 맞게 자동 보정.
    - DDP의 'module.' 제거
    - wrapper의 'model.' 유무 맞추기
    """
    model_keys = list(model.state_dict().keys())

    def model_expects(prefix: str) -> bool:
        return any(k.startswith(prefix) for k in model_keys)

    def sd_has(prefix: str) -> bool:
        return any(k.startswith(prefix) for k in sd.keys())

    # 1) 흔한 DDP prefix 제거
    sd = _maybe_strip_prefix(sd, "module.", ratio_thr=0.5)

    # 2) wrapper prefix('model.') 정렬
    if model_expects("model.") and not sd_has("model."):
        sd = _maybe_add_prefix(sd, "model.")
    elif (not model_expects("model.")) and sd_has("model."):
        sd = _maybe_strip_prefix(sd, "model.", ratio_thr=0.5)

    return sd


def load_model_from_ckpt(
    ckpt_path: str,
    device: torch.device,
    cfg_model,
    load_mode: str = "auto",
) -> nn.Module:
    """
    load_mode:
      - "simple": (첫 번째 방식) prefix가 '전부' 붙어있을 때만 strip (module./model.)
      - "remap":  (두 번째 방식) prefix strip/add를 모델 키에 맞춰 자동 보정
      - "auto":   모델명으로 휴리스틱 + remap 안전망
    """
    loaded = torch.load(ckpt_path, map_location="cpu")

    # (호환) Entire model saved
    if isinstance(loaded, torch.nn.Module):
        return loaded.to(device)

    # (호환) dict with "model" as nn.Module
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], torch.nn.Module):
        return loaded["model"].to(device)

    # state_dict
    sd = _extract_state_dict(loaded)
    if sd is None:
        raise ValueError(f"Unsupported checkpoint object: {type(loaded)}")

    model_name = str(cfg_model.name)

    # ---------- select mode ----------
    mode = str(load_mode).lower()
    if mode == "auto":
        # 현재 앙상블 기준
        # - hrnet_v2: simple 로딩
        # - UnetPlusPlus_*: remap 로딩
        if "unetplusplus" in model_name.lower(): #Wrapper사용함
            mode = "remap"
        else:
            mode = "simple"

    # ---------- build model ----------
    model = build_model_from_cfg(cfg_model).to(device)

    # ---------- fix prefixes ----------
    if mode == "simple":
        sd = _strip_prefix(sd, "module.")
        sd = _strip_prefix(sd, "model.")
    elif mode == "remap":
        sd = remap_state_dict_to_model(sd, model)
    else:
        raise ValueError(f"Unknown load_mode: {load_mode} (use simple/remap/auto)")

    missing, unexpected = model.load_state_dict(sd, strict=False)

    # 보기 좋게 요약 출력
    if missing or unexpected:
        print("[WARN] load_state_dict(strict=False):")
        if missing:
            print(f"  - Missing keys: {len(missing)} (show first 20)")
            print("    ", missing[:20], ("..." if len(missing) > 20 else ""))
        if unexpected:
            print(f"  - Unexpected keys: {len(unexpected)} (show first 20)")
            print("    ", unexpected[:20], ("..." if len(unexpected) > 20 else ""))
    else:
        print("[OK] load_state_dict: all keys matched!")

    return model


# -----------------------------
# Model output -> logits helper
# -----------------------------
def run_model_get_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)

    if isinstance(out, dict):
        if "out" in out:
            out = out["out"]
        else:
            out = next(iter(out.values()))
    elif isinstance(out, (list, tuple)):
        out = out[0]

    if not torch.is_tensor(out):
        raise ValueError(f"Model output is not a Tensor: {type(out)}")

    return out


def ensemble_average_logits(logits_list: List[torch.Tensor], mode: str = "logits") -> torch.Tensor:
    if len(logits_list) == 1:
        return logits_list[0]

    mode = str(mode).lower()
    if mode == "logits":
        return torch.stack(logits_list, dim=0).mean(dim=0)

    if mode == "prob":
        probs = torch.stack([torch.sigmoid(l) for l in logits_list], dim=0).mean(dim=0)
        probs = probs.clamp(1e-6, 1.0 - 1e-6)
        return torch.log(probs / (1.0 - probs))

    raise ValueError(f"Unknown ensemble average mode: {mode} (use logits/prob)")


# -----------------------------
# Preprocess helpers (per-model)
# -----------------------------
def to_chw_tensor(img: np.ndarray) -> torch.Tensor:
    # img: HWC float32
    return torch.from_numpy(img.transpose(2, 0, 1)).float()


def apply_tf_to_batch(imgs_raw: List[np.ndarray], tf) -> torch.Tensor:
    """
    Apply albumentations-like tf per image, return (B,3,H,W) float tensor on CPU.
    """
    xs = []
    for img in imgs_raw:
        out = tf(image=img)
        x = out["image"]
        if isinstance(x, np.ndarray):
            x = to_chw_tensor(x)
        else:
            x = x.float()
        xs.append(x)
    return torch.stack(xs, dim=0)


# -----------------------------
# ROI bbox utils
# -----------------------------
@dataclass
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int
    present: bool


def _expand_and_clip_bbox(min_x, min_y, max_x, max_y, img_w, img_h, margin_px, min_size):
    x1 = int(np.floor(min_x)) - int(margin_px)
    y1 = int(np.floor(min_y)) - int(margin_px)
    x2 = int(np.ceil(max_x)) + int(margin_px)
    y2 = int(np.ceil(max_y)) + int(margin_px)

    x1 = max(0, min(x1, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    x2 = max(x1 + 1, min(x2, img_w))
    y2 = max(y1 + 1, min(y2, img_h))

    w = x2 - x1
    h = y2 - y1
    if w < int(min_size):
        pad = int(min_size) - w
        x1 = max(0, x1 - pad // 2)
        x2 = min(img_w, x1 + int(min_size))
    if h < int(min_size):
        pad = int(min_size) - h
        y1 = max(0, y1 - pad // 2)
        y2 = min(img_h, y1 + int(min_size))

    x2 = max(x1 + 1, min(x2, img_w))
    y2 = max(y1 + 1, min(y2, img_h))
    return x1, y1, x2, y2


def build_bbox_from_prob(prob_chw: torch.Tensor, subset_inds: List[int], thr: float, margin_px: int, min_area: int, min_size: int) -> BBox:
    S = int(prob_chw.shape[-1])
    union = (prob_chw[subset_inds] > float(thr)).any(dim=0).detach().cpu().numpy().astype(np.uint8)

    ys, xs = np.where(union > 0)
    if xs.size == 0:
        return BBox(0, 0, S, S, present=False)
    if int(xs.size) < int(min_area):
        return BBox(0, 0, S, S, present=False)

    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())

    x1, y1, x2, y2 = _expand_and_clip_bbox(
        min_x, min_y, max_x, max_y,
        img_w=S, img_h=S,
        margin_px=margin_px,
        min_size=min_size,
    )
    return BBox(x1, y1, x2, y2, present=True)


def scale_bbox_xyxy(bbox: BBox, src_w: int, src_h: int, dst_w: int, dst_h: int) -> Tuple[int, int, int, int]:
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


def crop_np(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    return img[y1:y2, x1:x2, :]


# -----------------------------
# BBox visualization
# -----------------------------
def save_bbox_vis(
    save_path: str,
    img_raw: np.ndarray,
    finger_bbox: Optional[Tuple[int, int, int, int]],
    carpel_bbox: Optional[Tuple[int, int, int, int]],
    title: str = "",
):
    img = (img_raw * 255.0).clip(0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.axis("off")
    plt.title(title)

    ax = plt.gca()
    if finger_bbox is not None:
        x1, y1, x2, y2 = finger_bbox
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=2))
    if carpel_bbox is not None:
        x1, y1, x2, y2 = carpel_bbox
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=2, linestyle="--"))

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# -----------------------------
# Specs
# -----------------------------
@dataclass
class BaseModelSpec:
    name: str
    ckpt: str
    input_size: int
    preprocess_name: str
    pretrained: bool
    model: nn.Module
    tf: Any


@dataclass
class ROIModelSpec:
    model_name: str
    ckpt: str
    input_size: int
    preprocess_name: str
    pretrained: bool
    model: nn.Module
    tf: Any


# -----------------------------
# Main inference (ensemble + optional ROI refinement)
# -----------------------------
@torch.no_grad()
def infer_ensemble_to_csv_multi(
    base_specs: List[BaseModelSpec],
    finger_spec: Optional[ROIModelSpec],
    carpel_spec: Optional[ROIModelSpec],
    loader: DataLoader,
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
    ensemble_avg_mode: str,
    bbox_vis_dir: Optional[str] = None,
    bbox_vis_max: int = 50,
    bbox_vis_only_present: bool = False,
) -> pd.DataFrame:
    for s in base_specs:
        s.model.eval()
    if use_finger:
        if finger_spec is None:
            raise ValueError("use_finger=True but finger_spec is None")
        finger_spec.model.eval()
    if use_carpel:
        if carpel_spec is None:
            raise ValueError("use_carpel=True but carpel_spec is None")
        carpel_spec.model.eval()

    finger_inds = [CLASS2IND[n] for n in FINGER_SUBSET]
    carpel_inds = [CLASS2IND[n] for n in CARPEL_SUBSET]

    rles: List[str] = []
    classes: List[str] = []
    image_names: List[str] = []

    vis_count = 0
    if bbox_vis_dir is not None:
        os.makedirs(bbox_vis_dir, exist_ok=True)

    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" else torch.cpu.amp.autocast

    for imgs_raw, rels, hws in tqdm(loader, total=len(loader)):
        B = len(imgs_raw)

        # -------------------------------------------------
        # 1) Base ensemble forward (per-model preprocess)
        # -------------------------------------------------
        logits_full_list = []
        logits_bbox_list = []

        with autocast_ctx(enabled=bool(amp)):
            for s in base_specs:
                x_cpu = apply_tf_to_batch(imgs_raw, s.tf)               # (B,3,Si,Si) on CPU
                x = x_cpu.to(device, non_blocking=True)

                logits = run_model_get_logits(s.model, x)               # (B,C,h,w) model-dependent
                logits_bbox = F.interpolate(logits, size=(roi_bbox_size, roi_bbox_size), mode="bilinear", align_corners=False)
                logits_full = F.interpolate(logits, size=(output_size, output_size), mode="bilinear", align_corners=False)

                logits_bbox_list.append(logits_bbox)
                logits_full_list.append(logits_full)

        base_logits_bbox = ensemble_average_logits(logits_bbox_list, mode=ensemble_avg_mode)  # (B,C,S,S)
        base_prob_bbox = torch.sigmoid(base_logits_bbox)

        base_logits_full = ensemble_average_logits(logits_full_list, mode=ensemble_avg_mode)  # (B,C,Out,Out)

        # -------------------------------------------------
        # 2) ROI bbox extract (per-image)
        # -------------------------------------------------
        finger_bbox_raw_list: List[Optional[Tuple[int, int, int, int]]] = [None] * B
        carpel_bbox_raw_list: List[Optional[Tuple[int, int, int, int]]] = [None] * B

        finger_bbox_out_list: List[Optional[Tuple[int, int, int, int]]] = [None] * B
        carpel_bbox_out_list: List[Optional[Tuple[int, int, int, int]]] = [None] * B

        for i in range(B):
            h0, w0 = hws[i]

            if use_finger:
                bb = build_bbox_from_prob(
                    base_prob_bbox[i], finger_inds,
                    thr=roi_thr, margin_px=roi_margin_px,
                    min_area=roi_min_area, min_size=roi_min_size,
                )
                x1s, y1s, x2s, y2s = scale_bbox_xyxy(bb, roi_bbox_size, roi_bbox_size, w0, h0)
                finger_bbox_raw_list[i] = (x1s, y1s, x2s, y2s)

                xo1, yo1, xo2, yo2 = scale_bbox_xyxy(bb, roi_bbox_size, roi_bbox_size, output_size, output_size)
                finger_bbox_out_list[i] = (xo1, yo1, xo2, yo2)

            if use_carpel:
                bb = build_bbox_from_prob(
                    base_prob_bbox[i], carpel_inds,
                    thr=roi_thr, margin_px=roi_margin_px,
                    min_area=roi_min_area, min_size=roi_min_size,
                )
                x1s, y1s, x2s, y2s = scale_bbox_xyxy(bb, roi_bbox_size, roi_bbox_size, w0, h0)
                carpel_bbox_raw_list[i] = (x1s, y1s, x2s, y2s)

                xo1, yo1, xo2, yo2 = scale_bbox_xyxy(bb, roi_bbox_size, roi_bbox_size, output_size, output_size)
                carpel_bbox_out_list[i] = (xo1, yo1, xo2, yo2)

        # -------------------------------------------------
        # 3) bbox visualization (optional)
        # -------------------------------------------------
        if bbox_vis_dir is not None and vis_count < int(bbox_vis_max):
            for i in range(B):
                if vis_count >= int(bbox_vis_max):
                    break
                if bbox_vis_only_present:
                    ok = False
                    if use_finger and finger_bbox_raw_list[i] is not None:
                        x1, y1, x2, y2 = finger_bbox_raw_list[i]
                        ok = ok or ((x2 - x1) * (y2 - y1) > 0)
                    if use_carpel and carpel_bbox_raw_list[i] is not None:
                        x1, y1, x2, y2 = carpel_bbox_raw_list[i]
                        ok = ok or ((x2 - x1) * (y2 - y1) > 0)
                    if not ok:
                        continue

                img_name = os.path.basename(rels[i])
                save_path = os.path.join(bbox_vis_dir, f"{vis_count:04d}_{img_name}.png")
                save_bbox_vis(
                    save_path=save_path,
                    img_raw=imgs_raw[i],
                    finger_bbox=finger_bbox_raw_list[i] if use_finger else None,
                    carpel_bbox=carpel_bbox_raw_list[i] if use_carpel else None,
                    title=img_name,
                )
                vis_count += 1

        # -------------------------------------------------
        # 4) ROI refinement (per-image) with per-ROI preprocess
        # -------------------------------------------------
        def _roi_logits_to_subset(roi_logits: torch.Tensor, subset_inds: List[int]) -> torch.Tensor:
            C = int(roi_logits.shape[1])
            if C == len(CLASSES):
                return roi_logits[:, subset_inds]
            if C == len(subset_inds):
                return roi_logits
            raise ValueError(f"ROI model output channels mismatch: got {C}, expected {len(CLASSES)} or {len(subset_inds)}")

        if use_finger and finger_spec is not None:
            for i in range(B):
                x1, y1, x2, y2 = finger_bbox_raw_list[i]
                X1, Y1, X2, Y2 = finger_bbox_out_list[i]
                if (x2 - x1) <= 1 or (y2 - y1) <= 1:
                    continue

                crop = crop_np(imgs_raw[i], x1, y1, x2, y2)
                out = finger_spec.tf(image=crop)
                crop_tf = out["image"]
                crop_t = to_chw_tensor(crop_tf) if isinstance(crop_tf, np.ndarray) else crop_tf.float()
                crop_t = crop_t.unsqueeze(0).to(device, non_blocking=True)

                with autocast_ctx(enabled=bool(amp)):
                    roi_logits = run_model_get_logits(finger_spec.model, crop_t)  # (1,C,h,w)

                ph, pw = (Y2 - Y1), (X2 - X1)
                roi_logits = F.interpolate(roi_logits, size=(ph, pw), mode="bilinear", align_corners=False)
                roi_sub = _roi_logits_to_subset(roi_logits, finger_inds)

                base_patch = base_logits_full[i, finger_inds, Y1:Y2, X1:X2]
                roi_patch = roi_sub.squeeze(0)

                roi_conf = torch.sigmoid(roi_patch).mean(dim=(1, 2), keepdim=True)
                gate = (roi_conf > 0.25).to(dtype=base_patch.dtype)

                update = (roi_patch - base_patch) * gate * base_patch.new_tensor(float(alpha_finger))
                update = update.clamp(base_patch.new_tensor(-2.0), base_patch.new_tensor(2.0))
                base_logits_full[i, finger_inds, Y1:Y2, X1:X2] = base_patch + update

        if use_carpel and carpel_spec is not None:
            for i in range(B):
                x1, y1, x2, y2 = carpel_bbox_raw_list[i]
                X1, Y1, X2, Y2 = carpel_bbox_out_list[i]
                if (x2 - x1) <= 1 or (y2 - y1) <= 1:
                    continue

                crop = crop_np(imgs_raw[i], x1, y1, x2, y2)
                out = carpel_spec.tf(image=crop)
                crop_tf = out["image"]
                crop_t = to_chw_tensor(crop_tf) if isinstance(crop_tf, np.ndarray) else crop_tf.float()
                crop_t = crop_t.unsqueeze(0).to(device, non_blocking=True)

                with autocast_ctx(enabled=bool(amp)):
                    roi_logits = run_model_get_logits(carpel_spec.model, crop_t)

                ph, pw = (Y2 - Y1), (X2 - X1)
                roi_logits = F.interpolate(roi_logits, size=(ph, pw), mode="bilinear", align_corners=False)
                roi_sub = _roi_logits_to_subset(roi_logits, carpel_inds)

                base_patch = base_logits_full[i, carpel_inds, Y1:Y2, X1:X2]
                roi_patch = roi_sub.squeeze(0)

                roi_conf = torch.sigmoid(roi_patch).mean(dim=(1, 2), keepdim=True)
                gate = (roi_conf > 0.25).to(dtype=base_patch.dtype)

                update = (roi_patch - base_patch) * gate * base_patch.new_tensor(float(alpha_carpel))
                update = update.clamp(base_patch.new_tensor(-2.0), base_patch.new_tensor(2.0))
                base_logits_full[i, carpel_inds, Y1:Y2, X1:X2] = base_patch + update

        # -------------------------------------------------
        # 5) Final -> threshold -> RLE
        # -------------------------------------------------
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

    if not hasattr(cfg, "ensemble"):
        raise ValueError("Config must contain 'ensemble:' section for this script.")
    ens = cfg.ensemble

    # paths
    split_dir = str(cfg.data.split_dir)
    fold = int(cfg.data.fold)
    image_root = str(cfg.data.image_root)

    infer_cfg = cfg.infer
    batch_size = int(infer_cfg.batch_size)
    num_workers = int(infer_cfg.num_workers)
    final_thr = float(infer_cfg.thr)
    default_input_size = int(getattr(infer_cfg, "input_size", 512))
    output_size = int(infer_cfg.output_size)

    # device
    device_name = str(getattr(ens, "device", "cuda"))
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    device = torch.device(device_name)

    # ensemble average mode
    ensemble_avg_mode = "logits"
    if hasattr(cfg, "tta") and hasattr(cfg.tta, "average"):
        ensemble_avg_mode = str(cfg.tta.average)

    amp = bool(getattr(ens, "amp", True))

    # ROI flags/params
    use_finger = bool(getattr(ens, "use_finger", False))
    use_carpel = bool(getattr(ens, "use_carpel", False))

    alpha_finger = float(getattr(ens, "alpha_finger", 1.0))
    alpha_carpel = float(getattr(ens, "alpha_carpel", 1.0))

    roi_bbox_size = int(getattr(ens, "roi_bbox_size", 512))
    roi_thr = float(getattr(ens, "roi_thr", 0.25))
    roi_margin_px = int(getattr(ens, "roi_margin_px", 0))
    roi_min_area = int(getattr(ens, "roi_min_area", 200))
    roi_min_size = int(getattr(ens, "roi_min_size", 16))

    # val files
    val_files = load_val_list_from_split_dir(split_dir, fold)

    # loader (RAW)
    ds = XRayValDatasetRaw(image_root=image_root, filenames=val_files)
    loader = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn_raw,
    )

    # -------------------------
    # Load base models (per-model cfg)
    # -------------------------
    default_preprocess_name = str(cfg.preprocess.name) if hasattr(cfg, "preprocess") else "resize"
    default_pretrained = bool(getattr(getattr(cfg, "model", {}), "pretrained", False))

    base_models_cfg = list(getattr(ens, "base_models", []))
    if len(base_models_cfg) == 0:
        raise ValueError("ensemble.base_models must be a non-empty list")

    base_specs: List[BaseModelSpec] = []
    print("[Load] base_models:")
    for mcfg in base_models_cfg:
        name = str(mcfg.name)
        ckpt = str(mcfg.ckpt)
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Base checkpoint not found: {ckpt}")

        input_size = int(getattr(mcfg, "input_size", default_input_size))
        preprocess_name = default_preprocess_name
        if hasattr(mcfg, "preprocess") and hasattr(mcfg.preprocess, "name"):
            preprocess_name = str(mcfg.preprocess.name)

        pretrained = bool(getattr(mcfg, "pretrained", default_pretrained))
        # cfg.model.pretrained 같은 fallback 값을 base model cfg에도 주입해
        # build_model_from_cfg가 pretrained를 항상 전달할 수 있게 함
        if not hasattr(mcfg, "pretrained"):
            try:
                with OmegaConf.open_dict(mcfg):
                    mcfg.pretrained = pretrained
            except Exception:
                pass

        tf = Pre.build_preprocess(name=preprocess_name, input_size=input_size)
        load_mode = str(getattr(mcfg, "load_mode", "auto"))
        model = load_model_from_ckpt(ckpt_path=ckpt, device=device, cfg_model=mcfg, load_mode=load_mode)

        print(f"  - name={name} ckpt={ckpt} input_size={input_size} preprocess={preprocess_name}")
        base_specs.append(BaseModelSpec(
            name=name, ckpt=ckpt, input_size=input_size, preprocess_name=preprocess_name,
            pretrained=pretrained, model=model, tf=tf
        ))

    # -------------------------
    # Load ROI models (optional)
    # -------------------------
    finger_spec = None
    carpel_spec = None

    if use_finger:
        if not hasattr(ens, "finger"):
            raise ValueError("use_finger=True but ensemble.finger is missing")
        f = ens.finger
        model_name = str(f.model_name)
        ckpt = str(f.ckpt)
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Finger ROI checkpoint not found: {ckpt}")

        input_size = int(getattr(f, "input_size", default_input_size))
        preprocess_name = str(getattr(getattr(f, "preprocess", {}), "name", default_preprocess_name))
        pretrained = bool(getattr(f, "pretrained", default_pretrained))

        tf = Pre.build_preprocess(name=preprocess_name, input_size=input_size)
        cfg_model = OmegaConf.create({"name": model_name, "pretrained": pretrained})
        model = load_model_from_ckpt(ckpt_path=ckpt, device=device, cfg_model=cfg_model, load_mode="auto")

        print(f"[Load] finger: model={model_name} ckpt={ckpt} input_size={input_size} preprocess={preprocess_name}")
        finger_spec = ROIModelSpec(model_name=model_name, ckpt=ckpt, input_size=input_size,
                                   preprocess_name=preprocess_name, pretrained=pretrained,
                                   model=model, tf=tf)

    if use_carpel:
        if not hasattr(ens, "carpel"):
            raise ValueError("use_carpel=True but ensemble.carpel is missing")
        c = ens.carpel
        model_name = str(c.model_name)
        ckpt = str(c.ckpt)
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Carpel ROI checkpoint not found: {ckpt}")

        input_size = int(getattr(c, "input_size", default_input_size))
        preprocess_name = str(getattr(getattr(c, "preprocess", {}), "name", default_preprocess_name))
        pretrained = bool(getattr(c, "pretrained", default_pretrained))

        tf = Pre.build_preprocess(name=preprocess_name, input_size=input_size)
        cfg_model = OmegaConf.create({"name": model_name, "pretrained": pretrained})
        model = load_model_from_ckpt(ckpt_path=ckpt, device=device, cfg_model=cfg_model, load_mode="auto")

        print(f"[Load] carpel: model={model_name} ckpt={ckpt} input_size={input_size} preprocess={preprocess_name}")
        carpel_spec = ROIModelSpec(model_name=model_name, ckpt=ckpt, input_size=input_size,
                                   preprocess_name=preprocess_name, pretrained=pretrained,
                                   model=model, tf=tf)

    # bbox vis config (CLI)
    bbox_vis_dir = None
    bbox_vis_max = 50
    bbox_vis_only_present = False
    if args.bbox_vis:
        bbox_vis_dir = str(getattr(ens, "bbox_vis_dir", f"./bbox_vis/{cfg.exp.name}"))
        bbox_vis_max = int(getattr(ens, "bbox_vis_max", 50))
        bbox_vis_only_present = bool(getattr(ens, "bbox_vis_only_present", False))
        print(f"[BBoxVis] enabled: dir={bbox_vis_dir}, max={bbox_vis_max}, only_present={bbox_vis_only_present}")

    # output csv
    out_csv = str(getattr(ens, "out_csv", f"val_output_{cfg.exp.name}_fold{fold}.csv"))

    df = infer_ensemble_to_csv_multi(
        base_specs=base_specs,
        finger_spec=finger_spec,
        carpel_spec=carpel_spec,
        loader=loader,
        output_size=output_size,
        final_thr=final_thr,
        roi_bbox_size=roi_bbox_size,
        roi_thr=roi_thr,
        roi_margin_px=roi_margin_px,
        roi_min_area=roi_min_area,
        roi_min_size=roi_min_size,
        use_finger=use_finger,
        use_carpel=use_carpel,
        alpha_finger=alpha_finger,
        alpha_carpel=alpha_carpel,
        amp=amp,
        device=device,
        ensemble_avg_mode=ensemble_avg_mode,
        bbox_vis_dir=bbox_vis_dir,
        bbox_vis_max=bbox_vis_max,
        bbox_vis_only_present=bbox_vis_only_present,
    )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[DONE] {out_csv} 생성완료")


if __name__ == "__main__":
    main()