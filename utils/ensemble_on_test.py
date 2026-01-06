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
    p.add_argument("--out_csv", type=str, default=None, help="override output csv path")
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
# Test file discovery
# -----------------------------
def list_png_relpaths(image_root: str) -> List[str]:
    """
    image_root 아래의 모든 png를 재귀적으로 찾고, image_root 기준 상대경로로 반환
    """
    pngs = {
        os.path.relpath(os.path.join(root, fname), start=image_root)
        for root, _dirs, files in os.walk(image_root)
        for fname in files
        if os.path.splitext(fname)[1].lower() == ".png"
    }
    return sorted(list(pngs))


# -----------------------------
# Dataset (RAW only)
# -----------------------------
class XRayTestDatasetRaw(Dataset):
    """
    return:
      - img_raw: 원본 float32 numpy (H0,W0,3)
      - rel: image_rel
      - (h0,w0): 원본 크기
    """
    def __init__(self, image_root: str, filenames: List[str]):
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
# Model build + checkpoint load
# -----------------------------
def build_model_from_cfg(cfg_model) -> nn.Module:
    """
    cfg_model.name(or model_name) 기반으로 src/models/<name>.py 의 build_model(**kwargs) 호출.
    - cfg_model: OmegaConf node (base model 항목, ROI 항목 등)
    """
    model_name = str(cfg_model.name) if hasattr(cfg_model, "name") else str(cfg_model.model_name)
    num_classes = len(CLASSES)

    module = importlib.import_module(f"src.models.{model_name}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"src/models/{model_name}.py must define build_model(num_classes, pretrained, **kwargs)")

    # build_model로 넘기면 안 되는(inference-only) 키들
    ignore_keys = {
        "name", "model_name",
        "ckpt", "ckpt_path",
        "input_size", "output_size",
        "preprocess",
        "load_mode",
        "tta",
        "device", "amp",
        "thr",
    }

    kwargs = {}
    if hasattr(cfg_model, "items"):
        for k, v in cfg_model.items():
            if k in ignore_keys:
                continue
            kwargs[k] = v

    # num_classes는 강제로 덮어씀
    kwargs["num_classes"] = num_classes
    return module.build_model(**kwargs)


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


def _count_prefix(sd, prefix: str) -> int:
    return sum(1 for k in sd.keys() if k.startswith(prefix))


def _maybe_strip_prefix(sd, prefix: str, ratio_thr: float = 0.8):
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

    sd = _maybe_strip_prefix(sd, "module.", ratio_thr=0.5)

    if model_expects("model.") and not sd_has("model."):
        sd = _maybe_add_prefix(sd, "model.")
    elif (not model_expects("model.")) and sd_has("model."):
        sd = _maybe_strip_prefix(sd, "model.", ratio_thr=0.5)

    return sd


def load_model_from_ckpt(ckpt_path: str, device: torch.device, cfg_model, load_mode: str = "auto") -> nn.Module:
    """
    load_mode:
      - "simple": module./model. prefix만 strip 후 load_state_dict
      - "remap": model 키에 맞춰 자동 remap (prefix add/strip)
      - "auto": remap로 한번 시도 후, 문제가 심하면 simple로 재시도
    """
    loaded = torch.load(ckpt_path, map_location="cpu")

    # (호환) Entire model saved
    if isinstance(loaded, nn.Module):
        return loaded.to(device)

    # (호환) dict with "model" as nn.Module
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], nn.Module):
        return loaded["model"].to(device)

    sd = _extract_state_dict(loaded)
    if sd is None:
        raise ValueError(f"Unsupported checkpoint object: {type(loaded)}")

    model = build_model_from_cfg(cfg_model).to(device)

    def _load_with(sd_to_load):
        missing, unexpected = model.load_state_dict(sd_to_load, strict=False)
        return missing, unexpected

    def _simple(sd_in):
        sd_out = _maybe_strip_prefix(sd_in, "module.", ratio_thr=0.5)
        sd_out = _maybe_strip_prefix(sd_out, "model.", ratio_thr=0.5)
        return sd_out

    missing = unexpected = []
    if load_mode == "simple":
        sd2 = _simple(sd)
        missing, unexpected = _load_with(sd2)

    elif load_mode == "remap":
        sd2 = remap_state_dict_to_model(sd, model)
        missing, unexpected = _load_with(sd2)

    else:  # auto
        sd2 = remap_state_dict_to_model(sd, model)
        missing, unexpected = _load_with(sd2)

        # 너무 많이 안 맞으면 simple로 한 번 더 시도
        if (len(missing) + len(unexpected)) > 0:
            sd3 = _simple(sd)
            missing2, unexpected2 = _load_with(sd3)
            if (len(missing2) + len(unexpected2)) < (len(missing) + len(unexpected)):
                missing, unexpected = missing2, unexpected2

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
# TTA (base models only)
# -----------------------------
def _tta_get(tta_cfg, key: str, default=None):
    if tta_cfg is None:
        return default
    if isinstance(tta_cfg, dict):
        return tta_cfg.get(key, default)
    return getattr(tta_cfg, key, default)


def _normalize_tta_cfg(tta_cfg) -> Dict[str, Any]:
    return {
        "enabled": bool(_tta_get(tta_cfg, "enabled", False)),
        "hflip": bool(_tta_get(tta_cfg, "hflip", False)),
        "vflip": bool(_tta_get(tta_cfg, "vflip", False)),
        "scales": _tta_get(tta_cfg, "scales", None),
        "average": str(_tta_get(tta_cfg, "average", "logits")),
    }


def _print_tta_cfg(prefix: str, tta_cfg):
    t = _normalize_tta_cfg(tta_cfg)
    if not t["enabled"]:
        print(f"[TTA] {prefix}: disabled")
        return

    transforms = ["identity"]
    if t["hflip"]:
        transforms.append("hflip")
    if t["vflip"]:
        transforms.append("vflip")

    scales = t["scales"]
    if not scales:
        scales_str = "base(input_size)"
        n_scales = 1
    else:
        scales_str = str(list(scales))
        n_scales = len(scales)

    n_tta = n_scales * len(transforms)
    print(f"[TTA] {prefix}: enabled")
    print(f"      transforms: {', '.join(transforms)}")
    print(f"      scales: {scales_str}")
    print(f"      average: {t['average']}")
    print(f"      total forward passes per image: {n_tta} (= {n_scales} scales × {len(transforms)} transforms)")


def run_model_get_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    다양한 segmentation 모델 출력 형식을 logits Tensor로 통일.

    지원:
      - Tensor
      - dict: torchvision segmentation (e.g. {"out": logits, "aux": ...})
      - (logits, aux...) / [logits, ...]
    """
    out = model(x)

    # torchvision segmentation 계열: dict 반환
    if isinstance(out, dict):
        if "out" in out:
            out = out["out"]
        else:
            # 첫 tensor value를 사용 (예: {"logits": ...})
            vals = list(out.values())
            out = vals[0]
            # 값이 dict일 수도 있으니 한 번 더 방어
            if isinstance(out, dict):
                out = out.get("out", next(iter(out.values())))

    # (logits, aux...) 형태
    if isinstance(out, (tuple, list)):
        out = out[0]

    if not torch.is_tensor(out):
        raise ValueError(f"Model output is not a Tensor: {type(out)}")

    return out


def predict_with_tta_local(model: nn.Module, x: torch.Tensor, tta_cfg, amp: bool, device: torch.device) -> torch.Tensor:
    """
    x: (B,3,H,W) where H=W=input_size (after preprocess)
    return: logits averaged with TTA, aligned to (H,W)
    """
    t = _normalize_tta_cfg(tta_cfg)
    if not t["enabled"]:
        return run_model_get_logits(model, x)

    B, C_in, H0, W0 = x.shape
    scales = t["scales"] or [1.0]

    transforms = [("identity", False, False)]
    if t["hflip"]:
        transforms.append(("hflip", True, False))
    if t["vflip"]:
        transforms.append(("vflip", False, True))

    logits_list = []
    prob_list = []

    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" else torch.cpu.amp.autocast

    for s in scales:
        s = float(s)
        if abs(s - 1.0) < 1e-6:
            x_s = x
        else:
            Hs = max(16, int(round(H0 * s)))
            Ws = max(16, int(round(W0 * s)))
            x_s = F.interpolate(x, size=(Hs, Ws), mode="bilinear", align_corners=False)

        for _name, do_h, do_v in transforms:
            x_t = x_s
            if do_h:
                x_t = torch.flip(x_t, dims=[3])
            if do_v:
                x_t = torch.flip(x_t, dims=[2])

            with autocast_ctx(enabled=bool(amp)):
                logits = run_model_get_logits(model, x_t)

            # logits spatial align -> x_s size
            logits = F.interpolate(logits, size=(x_s.shape[-2], x_s.shape[-1]), mode="bilinear", align_corners=False)

            # invert flip on logits
            if do_h:
                logits = torch.flip(logits, dims=[3])
            if do_v:
                logits = torch.flip(logits, dims=[2])

            # back to base size
            if logits.shape[-2:] != (H0, W0):
                logits = F.interpolate(logits, size=(H0, W0), mode="bilinear", align_corners=False)

            if t["average"].lower() == "prob":
                prob_list.append(torch.sigmoid(logits))
            else:
                logits_list.append(logits)

    if t["average"].lower() == "prob":
        probs = torch.stack(prob_list, dim=0).mean(dim=0)
        # 안전하게 logit으로 변환 (EPS)
        eps = 1e-6
        probs = probs.clamp(eps, 1 - eps)
        return torch.log(probs / (1 - probs))
    else:
        return torch.stack(logits_list, dim=0).mean(dim=0)


# -----------------------------
# Preprocess helpers
# -----------------------------
def apply_tf_to_batch(imgs_raw: List[np.ndarray], tf) -> torch.Tensor:
    """
    imgs_raw: list of float32 numpy (H0,W0,3), range [0,1]
    tf: albumentations Compose expecting image=...
    return torch tensor on CPU: (B,3,H,W)
    """
    xs = []
    for img in imgs_raw:
        out = tf(image=img)
        x = out["image"]  # (H,W,3) float32
        x = x.transpose(2, 0, 1)
        xs.append(torch.from_numpy(x).float())
    return torch.stack(xs, dim=0)


# -----------------------------
# Ensemble helpers
# -----------------------------
def ensemble_average_logits(logits_list: List[torch.Tensor], mode: str = "logits") -> torch.Tensor:
    """
    logits_list: list of (B,C,H,W)
    mode:
      - "logits": average logits directly
      - "prob": average sigmoid(logits) then convert to logits
    """
    if len(logits_list) == 1:
        return logits_list[0]

    mode = str(mode).lower()
    if mode == "prob":
        probs = torch.stack([torch.sigmoid(x) for x in logits_list], dim=0).mean(dim=0)
        eps = 1e-6
        probs = probs.clamp(eps, 1 - eps)
        return torch.log(probs / (1 - probs))
    return torch.stack(logits_list, dim=0).mean(dim=0)


# -----------------------------
# ROI helpers (bbox extraction + ROI update)
# -----------------------------
def mask_to_bbox(mask2d: np.ndarray, thr: float, min_area: int, min_size: int) -> Optional[Tuple[int, int, int, int]]:
    """
    mask2d: (H,W) float or bool. 여기서는 prob map(0..1) 입력받음.
    return: (x1,y1,x2,y2) in [0,W/H] coords or None
    """
    m = (mask2d >= thr).astype(np.uint8)
    if m.sum() < min_area:
        return None

    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return None

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    w = x2 - x1 + 1
    h = y2 - y1 + 1
    if w < min_size or h < min_size:
        return None
    return x1, y1, x2, y2


def expand_bbox(x1, y1, x2, y2, margin_px: int, W: int, H: int) -> Tuple[int, int, int, int]:
    x1 = max(0, x1 - margin_px)
    y1 = max(0, y1 - margin_px)
    x2 = min(W - 1, x2 + margin_px)
    y2 = min(H - 1, y2 + margin_px)
    return x1, y1, x2, y2


def crop_and_resize(img_raw: np.ndarray, bbox: Tuple[int, int, int, int], out_size: int) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    crop = img_raw[y1:y2+1, x1:x2+1, :]
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return crop.astype(np.float32)


def paste_patch(logits_full: torch.Tensor, patch_logits: torch.Tensor, bbox: Tuple[int, int, int, int], alpha: float,
               channel_inds: Optional[List[int]] = None):
    """
    logits_full: (C,H,W) tensor on CPU
    patch_logits: (C, S, S) tensor on CPU (ROI model output resized to bbox size)
    bbox: in full resolution coords (H,W)
    alpha: update strength
    channel_inds: None이면 전체 채널 업데이트, 아니면 해당 채널만 업데이트
    """

    #CPU bilinear interpolate는 fp16 미지원 -> patch만 float32로
    if (not patch_logits.is_cuda) and patch_logits.dtype == torch.float16:
        patch_logits = patch_logits.float()
    x1, y1, x2, y2 = bbox
    H = y2 - y1 + 1
    W = x2 - x1 + 1

    patch = F.interpolate(patch_logits.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze(0)

    if channel_inds is None:
        logits_full[:, y1:y2+1, x1:x2+1] = logits_full[:, y1:y2+1, x1:x2+1] + alpha * patch
    else:
        logits_full[channel_inds, y1:y2+1, x1:x2+1] = logits_full[channel_inds, y1:y2+1, x1:x2+1] + alpha * patch[channel_inds]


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
    tta: Any  # per-model tta config (OmegaConf node or dict)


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
# Main inference (test: ensemble + optional ROI refinement)
# -----------------------------
@torch.no_grad()
def infer_ensemble_to_submission_csv(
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
) -> pd.DataFrame:
    for s in base_specs:
        s.model.eval()
    if use_finger and finger_spec is not None:
        finger_spec.model.eval()
    if use_carpel and carpel_spec is not None:
        carpel_spec.model.eval()

    finger_inds = [CLASS2IND[n] for n in FINGER_SUBSET]
    carpel_inds = [CLASS2IND[n] for n in CARPEL_SUBSET]

    rles: List[str] = []
    classes: List[str] = []
    image_names: List[str] = []

    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" else torch.cpu.amp.autocast

    for imgs_raw, rels, hws in tqdm(loader, total=len(loader)):
        B = len(imgs_raw)

        # -------------------------------------------------
        # 1) Base ensemble forward (per-model preprocess + per-model TTA)
        # -------------------------------------------------
        logits_full_list = []
        logits_bbox_list = []

        for s in base_specs:
            x_cpu = apply_tf_to_batch(imgs_raw, s.tf)               # (B,3,Si,Si) on CPU
            x = x_cpu.to(device, non_blocking=True)

            # base model에만 TTA 적용
            logits = predict_with_tta_local(s.model, x, s.tta, amp=amp, device=device)  # (B,C,Si,Si) aligned

            logits_bbox = F.interpolate(logits, size=(roi_bbox_size, roi_bbox_size), mode="bilinear", align_corners=False)
            logits_full = F.interpolate(logits, size=(output_size, output_size), mode="bilinear", align_corners=False)

            logits_bbox_list.append(logits_bbox)
            logits_full_list.append(logits_full)

        base_logits_bbox = ensemble_average_logits(logits_bbox_list, mode=ensemble_avg_mode)
        base_logits_full = ensemble_average_logits(logits_full_list, mode=ensemble_avg_mode)

        # prob for bbox detection
        base_prob_bbox = torch.sigmoid(base_logits_bbox).detach().cpu().numpy()  # (B,C,roi_bbox,roi_bbox)

        # -------------------------------------------------
        # 2) ROI bbox from base_prob_bbox
        # -------------------------------------------------
        # bbox는 roi_bbox_size 좌표계에서 얻고, output_size로 스케일 업해서 patch 업데이트
        scale_up = output_size / float(roi_bbox_size)

        # logits_full 업데이트는 CPU에서 patch 단위로 진행 (메모리/속도 균형)
        base_logits_full_cpu = base_logits_full.detach().float().cpu()  # (B,C,output,output)

        # -------------------------------------------------
        # 3) ROI refinement (optional, no TTA here)
        # -------------------------------------------------
        for i in range(B):
            # 각 이미지별 ROI bbox 찾기 (subset 합산)
            if use_finger and finger_spec is not None:
                # finger subset prob 합
                m = base_prob_bbox[i, finger_inds].max(axis=0)  # (roi_bbox,roi_bbox)
                bbox = mask_to_bbox(m, thr=roi_thr, min_area=roi_min_area, min_size=roi_min_size)
                if bbox is not None:
                    x1, y1, x2, y2 = expand_bbox(*bbox, margin_px=roi_margin_px, W=roi_bbox_size, H=roi_bbox_size)
                    # output_size 좌표로 변환
                    bx1 = int(round(x1 * scale_up))
                    by1 = int(round(y1 * scale_up))
                    bx2 = int(round(x2 * scale_up))
                    by2 = int(round(y2 * scale_up))
                    bx1, by1, bx2, by2 = expand_bbox(bx1, by1, bx2, by2, margin_px=0, W=output_size, H=output_size)

                    # output_size 좌표 bbox로 crop을 얻으려면 원본에서 crop -> output_size로 정렬이 필요
                    # 여기서는 간단히: 원본 이미지에서 bbox를 "비율"로 매핑해서 crop
                    h0, w0 = hws[i]
                    # bbox를 output_size 기준 비율 -> 원본으로 매핑
                    rx1 = int(round(bx1 / output_size * w0))
                    ry1 = int(round(by1 / output_size * h0))
                    rx2 = int(round(bx2 / output_size * w0))
                    ry2 = int(round(by2 / output_size * h0))
                    rx1, ry1, rx2, ry2 = expand_bbox(rx1, ry1, rx2, ry2, margin_px=0, W=w0, H=h0)

                    crop = crop_and_resize(imgs_raw[i], (rx1, ry1, rx2, ry2), out_size=finger_spec.input_size)
                    x_patch = finger_spec.tf(image=crop)["image"].transpose(2, 0, 1)
                    x_patch = torch.from_numpy(x_patch).float().unsqueeze(0).to(device)

                    with autocast_ctx(enabled=bool(amp)):
                        patch_logits = run_model_get_logits(finger_spec.model, x_patch)  # (1,C,h,w)
                    patch_logits = F.interpolate(patch_logits, size=(finger_spec.input_size, finger_spec.input_size), mode="bilinear", align_corners=False)
                    patch_logits_cpu = patch_logits.squeeze(0).detach().float().cpu()

                    paste_patch(base_logits_full_cpu[i], patch_logits_cpu, (bx1, by1, bx2, by2), alpha=alpha_finger, channel_inds=finger_inds)

            if use_carpel and carpel_spec is not None:
                m = base_prob_bbox[i, carpel_inds].max(axis=0)
                bbox = mask_to_bbox(m, thr=roi_thr, min_area=roi_min_area, min_size=roi_min_size)
                if bbox is not None:
                    x1, y1, x2, y2 = expand_bbox(*bbox, margin_px=roi_margin_px, W=roi_bbox_size, H=roi_bbox_size)
                    bx1 = int(round(x1 * scale_up))
                    by1 = int(round(y1 * scale_up))
                    bx2 = int(round(x2 * scale_up))
                    by2 = int(round(y2 * scale_up))
                    bx1, by1, bx2, by2 = expand_bbox(bx1, by1, bx2, by2, margin_px=0, W=output_size, H=output_size)

                    h0, w0 = hws[i]
                    rx1 = int(round(bx1 / output_size * w0))
                    ry1 = int(round(by1 / output_size * h0))
                    rx2 = int(round(bx2 / output_size * w0))
                    ry2 = int(round(by2 / output_size * h0))
                    rx1, ry1, rx2, ry2 = expand_bbox(rx1, ry1, rx2, ry2, margin_px=0, W=w0, H=h0)

                    crop = crop_and_resize(imgs_raw[i], (rx1, ry1, rx2, ry2), out_size=carpel_spec.input_size)
                    x_patch = carpel_spec.tf(image=crop)["image"].transpose(2, 0, 1)
                    x_patch = torch.from_numpy(x_patch).float().unsqueeze(0).to(device)

                    with autocast_ctx(enabled=bool(amp)):
                        patch_logits = run_model_get_logits(carpel_spec.model, x_patch)
                    patch_logits = F.interpolate(patch_logits, size=(carpel_spec.input_size, carpel_spec.input_size), mode="bilinear", align_corners=False)
                    patch_logits_cpu = patch_logits.squeeze(0).detach().cpu()

                    paste_patch(base_logits_full_cpu[i], patch_logits_cpu, (bx1, by1, bx2, by2), alpha=alpha_carpel, channel_inds=carpel_inds)

        # -------------------------------------------------
        # 4) Threshold + RLE (submission format)
        # -------------------------------------------------
        probs_full = torch.sigmoid(base_logits_full_cpu)  # (B,C,output,output) on CPU
        preds = (probs_full > float(final_thr)).numpy().astype(np.uint8)

        for i in range(B):
            # submission: image_name 은 보통 basename 사용
            img_name = os.path.basename(rels[i])
            for c in range(len(CLASSES)):
                rle = encode_mask_to_rle(preds[i, c])
                image_names.append(img_name)
                classes.append(IND2CLASS[c])
                rles.append(rle)

    df = pd.DataFrame({"image_name": image_names, "class": classes, "rle": rles})
    return df


def main():
    args = parse_args()
    cfg = load_cfg(args.config)

    # -------------------------
    # basic config
    # -------------------------
    ens = cfg.ensemble
    device = torch.device(str(getattr(ens, "device", "cuda")) if torch.cuda.is_available() else "cpu")
    amp = bool(getattr(ens, "amp", False))

    # NOTE: test에서는 split_csv를 쓰지 않고 image_root 전체 png를 대상으로 함
    image_root = str(cfg.data.test_image_root)
    if not os.path.isdir(image_root):
        raise FileNotFoundError(f"data.image_root not found: {image_root}")

    test_files = list_png_relpaths(image_root)
    if len(test_files) == 0:
        raise RuntimeError(f"No .png files found under: {image_root}")
    print(f"[Test] images: {len(test_files)} (root={image_root})")

    # infer defaults
    infer = cfg.infer
    batch_size = int(getattr(infer, "batch_size", 2))
    num_workers = int(getattr(infer, "num_workers", 2))
    final_thr = float(getattr(infer, "thr", 0.5))
    default_input_size = int(getattr(infer, "input_size", 512))
    output_size = int(getattr(infer, "output_size", 2048))

    # ensemble options
    ensemble_avg_mode = str(getattr(getattr(cfg, "tta", {}), "average", "logits"))
    roi_bbox_size = int(getattr(ens, "roi_bbox_size", 512))
    roi_thr = float(getattr(ens, "roi_thr", 0.25))
    roi_margin_px = int(getattr(ens, "roi_margin_px", 0))
    roi_min_area = int(getattr(ens, "roi_min_area", 200))
    roi_min_size = int(getattr(ens, "roi_min_size", 16))

    use_finger = bool(getattr(ens, "use_finger", False))
    use_carpel = bool(getattr(ens, "use_carpel", False))
    alpha_finger = float(getattr(ens, "alpha_finger", 1.0))
    alpha_carpel = float(getattr(ens, "alpha_carpel", 1.0))

    # loader (RAW)
    ds = XRayTestDatasetRaw(image_root=image_root, filenames=test_files)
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
    # Load base models (per-model cfg + per-model TTA)
    # -------------------------
    default_preprocess_name = str(cfg.preprocess.name) if hasattr(cfg, "preprocess") else "resize"
    default_pretrained = bool(getattr(getattr(cfg, "model", {}), "pretrained", False))
    global_tta_cfg = getattr(cfg, "tta", None)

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
        if not hasattr(mcfg, "pretrained"):
            try:
                with OmegaConf.open_dict(mcfg):
                    mcfg.pretrained = pretrained
            except Exception:
                pass

        tf = Pre.build_preprocess(name=preprocess_name, input_size=input_size)
        load_mode = str(getattr(mcfg, "load_mode", "auto"))
        model = load_model_from_ckpt(ckpt_path=ckpt, device=device, cfg_model=mcfg, load_mode=load_mode)

        # per-model TTA config (fallback: global cfg.tta)
        tta_cfg = getattr(mcfg, "tta", None)
        if tta_cfg is None:
            tta_cfg = global_tta_cfg

        print(f"  - name={name} ckpt={ckpt} input_size={input_size} preprocess={preprocess_name} load_mode={load_mode}")
        _print_tta_cfg(prefix=f"base/{name}", tta_cfg=tta_cfg)

        base_specs.append(BaseModelSpec(
            name=name, ckpt=ckpt, input_size=input_size, preprocess_name=preprocess_name,
            pretrained=pretrained, model=model, tf=tf, tta=tta_cfg
        ))

    # -------------------------
    # Load ROI models (optional, no TTA)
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
        if not hasattr(f, "pretrained"):
            try:
                with OmegaConf.open_dict(f):
                    f.pretrained = pretrained
            except Exception:
                pass

        tf = Pre.build_preprocess(name=preprocess_name, input_size=input_size)
        load_mode = str(getattr(f, "load_mode", "auto"))
        model = load_model_from_ckpt(ckpt_path=ckpt, device=device, cfg_model=f, load_mode=load_mode)

        print(f"[Load] finger: model={model_name} ckpt={ckpt} input_size={input_size} preprocess={preprocess_name} load_mode={load_mode}")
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
        if not hasattr(c, "pretrained"):
            try:
                with OmegaConf.open_dict(c):
                    c.pretrained = pretrained
            except Exception:
                pass

        tf = Pre.build_preprocess(name=preprocess_name, input_size=input_size)
        load_mode = str(getattr(c, "load_mode", "auto"))
        model = load_model_from_ckpt(ckpt_path=ckpt, device=device, cfg_model=c, load_mode=load_mode)

        print(f"[Load] carpel: model={model_name} ckpt={ckpt} input_size={input_size} preprocess={preprocess_name} load_mode={load_mode}")
        carpel_spec = ROIModelSpec(model_name=model_name, ckpt=ckpt, input_size=input_size,
                                   preprocess_name=preprocess_name, pretrained=pretrained,
                                   model=model, tf=tf)

    # -------------------------
    # Run inference
    # -------------------------
    out_csv = args.out_csv or str(getattr(ens, "out_csv", f"output_{cfg.exp.name}.csv"))
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    df = infer_ensemble_to_submission_csv(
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
    )

    df.to_csv(out_csv, index=False)
    print(f"[DONE] {out_csv} 생성완료")


if __name__ == "__main__":
    main()
