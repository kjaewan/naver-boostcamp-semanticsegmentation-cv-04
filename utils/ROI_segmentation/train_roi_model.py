# train_roi_model.py
# ROI-specialized training with:
# - GT ROI crop (from precomputed roi_fold{fold}.csv)
# - Bucket + Pad batching (reduce wasted padding)
# - Loss masking via per-sample unpad (no padded pixels contribute)
# - Loss = main_loss(on ROI subset channels) + other_weight * aux_loss(on other channels)
#
# Usage:
#   python train_roi_model.py --config experiments/exp.yaml --roi finger
#   python train_roi_model.py --config experiments/exp.yaml --roi carpel
#   python train_roi_model.py --config experiments/exp.yaml --roi finger --opts finger_roi_cfg.train.epochs=30
#
# Expected YAML additions (example):
#   finger_roi_cfg:
#     roi_csv: ./data/rois/roi_fold0.csv   # optional (default: <split_dir>/../rois/roi_fold{fold}.csv)
#     preprocess: {name: clahe_border_mask} # ROI 전용 preprocess preset (Resize는 가급적 비추천)
#     aug: {name: base}
#     train: {batch_size: 8, epochs: 10, val_every: 1}
#     roi_training:
#       other_weight: 0.1
#       bucket_sizes: [256, 384, 512, 768, 1024, 1536]
#       pad_divisor: 32
#       drop_last: true
#       num_workers: 4
#
#   carpel_roi_cfg:
#     roi_csv: ./data/rois/roi_fold0.csv
#     preprocess: {name: clahe_border_mask}
#     aug: {name: base}
#     train: {batch_size: 8, epochs: 10, val_every: 1}
#     roi_training:
#       other_weight: 0.1
#       bucket_sizes: [256, 384, 512, 768, 1024, 1536]
#       pad_divisor: 32
#       drop_last: true
#       num_workers: 4

from __future__ import annotations

import os
import json
import random
import argparse
import datetime
import importlib
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import albumentations as A
from omegaconf import OmegaConf

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.cuda.amp import autocast, GradScaler

import utils.augmentation as Aug
import utils.loss as L
import utils.optimizer as Opt
import utils.scheduler as Sch
import utils.preprocessing as Pre
import wandb
from functools import partial

CLASSES = [
    'finger-1', 'finger-2', 'finger-3', 'finger-4', 'finger-5',
    'finger-6', 'finger-7', 'finger-8', 'finger-9', 'finger-10',
    'finger-11', 'finger-12', 'finger-13', 'finger-14', 'finger-15',
    'finger-16', 'finger-17', 'finger-18', 'finger-19', 'Trapezium',
    'Trapezoid', 'Capitate', 'Hamate', 'Scaphoid', 'Lunate',
    'Triquetrum', 'Pisiform', 'Radius', 'Ulna',
]
CLASS2IND = {v: i for i, v in enumerate(CLASSES)}

# ROI subset definition
FINGER_SUBSET = ['finger-1', 'finger-2', 'finger-4', 'finger-5', 'finger-8', 'finger-9', 'finger-12', 'finger-13', 'finger-16', 'finger-17']
CARPEL_SUBSET = ['Trapezium', 'Trapezoid', 'Capitate', 'Hamate', 'Scaphoid', 'Lunate', 'Triquetrum', 'Pisiform']



RANDOM_SEED = 21
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


# -------------------------
# Config & W&B
# yaml 동일하게 사용. arg로 어떤 ROI을 학습시킬지 결정
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to yaml config")
    p.add_argument("--roi", type=str, required=True, choices=["finger", "carpel"], help="which ROI head to train")
    p.add_argument("--opts", nargs="*", default=[], help="Override config, e.g. finger_roi_cfg.train.epochs=30")
    return p.parse_args()


def load_cfg(args):
    cfg = OmegaConf.load(args.config)
    if args.opts:
        override_cfg = OmegaConf.from_dotlist(args.opts)
        cfg = OmegaConf.merge(cfg, override_cfg)
    OmegaConf.resolve(cfg)
    return cfg


def maybe_init_wandb(cfg, args, roi_name: str):
    wb = getattr(cfg.exp, "wandb", None)
    if wb is None:
        return None, 25

    enabled = bool(getattr(wb, "enabled", False))
    if (not enabled) or (wandb is None):
        return None, int(getattr(wb, "log_every", 25))

    mode = str(getattr(wb, "mode", "online"))
    project = str(getattr(wb, "project", "default"))
    entity = getattr(wb, "entity", None)
    tags = list(getattr(wb, "tags", [])) if getattr(wb, "tags", None) is not None else None
    # ROI 이름 태그에 붙여주기.
    if tags is None:
        tags = []
    tags = list(tags) + [f"roi:{roi_name}"]

    notes = str(getattr(wb, "notes", ""))

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    run = wandb.init(
        project=project,
        entity=entity,
        name=f"{str(cfg.exp.name)}_{roi_name}",
        config=cfg_dict,
        tags=tags,
        notes=notes,
        mode=mode,
    )

    try:
        run.config.update({"config_path": str(args.config)}, allow_val_change=True)
        if args.opts:
            run.config.update({"cli_overrides": list(args.opts)}, allow_val_change=True)
        run.config.update({"roi_name": roi_name}, allow_val_change=True)
    except Exception:
        pass

    log_every = int(getattr(wb, "log_every", 25))
    return run, log_every


# -------------------------
# Helper: model loader
# -------------------------
def load_model(model_name: str, num_classes: int, pretrained: bool):
    module = importlib.import_module(f"src.models.{model_name}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"src/models/{model_name}.py must define build_model(num_classes, pretrained, **kwargs)")
    return module.build_model(num_classes=num_classes, pretrained=pretrained)


# -------------------------
# ROI CSV utilities
# -------------------------
def default_roi_csv_path(cfg) -> str:
    fold = int(cfg.data.fold)
    # ./data/splits -> ./data/rois/roi_fold{fold}.csv
    return os.path.normpath(os.path.join(str(cfg.data.split_dir), "..", "rois", f"roi_fold{fold}.csv"))


@dataclass
class RoiSample:
    image_rel: str
    label_rel: str
    split: str
    x1: int
    y1: int
    x2: int
    y2: int
    img_w: int
    img_h: int


def _roi_col_prefix(roi_name: str) -> str:
    # In make_roi_from_gt.py: finger_x1.., carpal_x1..
    return "finger" if roi_name == "finger" else "carpal"


def load_roi_samples(roi_csv: str, roi_name: str, split: str, require_present: bool = True) -> List[RoiSample]:
    df = pd.read_csv(roi_csv)
    if "split" not in df.columns:
        raise ValueError(f"ROI csv must have 'split' column. Got columns: {list(df.columns)}")

    prefix = _roi_col_prefix(roi_name)
    need_cols = [
        "image_rel", "label_rel", "split", "img_w", "img_h",
        f"{prefix}_present", f"{prefix}_x1", f"{prefix}_y1", f"{prefix}_x2", f"{prefix}_y2",
    ]
    for c in need_cols:
        if c not in df.columns:
            raise ValueError(f"ROI csv missing column '{c}'. Got columns: {list(df.columns)}")

    sub = df[df["split"] == split].copy()
    if require_present:
        sub = sub[sub[f"{prefix}_present"] == 1].copy()

    samples: List[RoiSample] = []
    for r in sub.itertuples(index=False):
        samples.append(RoiSample(
            image_rel=str(getattr(r, "image_rel")),
            label_rel=str(getattr(r, "label_rel")),
            split=str(getattr(r, "split")),
            x1=int(getattr(r, f"{prefix}_x1")),
            y1=int(getattr(r, f"{prefix}_y1")),
            x2=int(getattr(r, f"{prefix}_x2")),
            y2=int(getattr(r, f"{prefix}_y2")),
            img_w=int(getattr(r, "img_w")),
            img_h=int(getattr(r, "img_h")),
        ))
    return samples


# -------------------------
# Dataset: crop image/mask to ROI bbox
# -------------------------
class XRayRoiDataset(Dataset):
    def __init__(
        self,
        samples: List[RoiSample],
        image_root: str,
        label_root: str,
        is_train: bool,
        transforms=None,
    ):
        self.samples = samples
        self.image_root = image_root
        self.label_root = label_root
        self.is_train = bool(is_train)
        self.transforms = transforms

        # Precompute crop sizes from ROI box
        # 나중에 bucketing할때 사용
        self.crop_sizes: List[Tuple[int, int]] = []
        for s in self.samples:
            h = max(1, int(s.y2) - int(s.y1))
            w = max(1, int(s.x2) - int(s.x1))
            self.crop_sizes.append((h, w))

    def __len__(self):
        return len(self.samples)

    def get_crop_hw(self, idx: int) -> Tuple[int, int]:
        return self.crop_sizes[idx]

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img_path = os.path.join(self.image_root, s.image_rel)
        lab_path = os.path.join(self.label_root, s.label_rel)

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        image = image.astype(np.float32) / 255.0  # HWC float

        h, w = image.shape[:2]
        # Full mask
        mask = np.zeros((h, w, len(CLASSES)), dtype=np.uint8)

        with open(lab_path, "r") as f:
            data = json.load(f)

        for ann in data.get("annotations", []):
            cls_name = ann["label"]
            if cls_name not in CLASS2IND:
                continue
            cls_idx = CLASS2IND[cls_name]
            pts = np.array(ann["points"], dtype=np.int32)
            ch = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(ch, [pts], 1)
            mask[..., cls_idx] = ch

        # ROI crop
        x1, y1, x2, y2 = int(s.x1), int(s.y1), int(s.x2), int(s.y2)
        # safety clamp
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))

        image = image[y1:y2, x1:x2, :]
        mask = mask[y1:y2, x1:x2, :]

        # Transforms: follow train.py convention (train: img+mask, valid: img only)
        if self.transforms is not None:
            if self.is_train:
                out = self.transforms(image=image, mask=mask)
                image = out["image"]
                mask = out["mask"]
            else:
                out = self.transforms(image=image)
                image = out["image"]

        # To tensor
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float()  # CHW
        else:
            image = image.float()

        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask.transpose(2, 0, 1)).float()  # CHW
        else:
            mask = mask.float()

        # Return original (unpadded) spatial size for loss masking
        oh, ow = int(mask.shape[-2]), int(mask.shape[-1])
        return image, mask, oh, ow


# -------------------------
# Bucketing + padding
# -------------------------
#일단 32의 배수로 변환.ex) x=100, divisor=32 -> 128로 변환
def _ceil_to(x: int, divisor: int) -> int: 
    if divisor <= 1:
        return int(x)
    return int(((x + divisor - 1) // divisor) * divisor)


def assign_bucket(max_hw: int, bucket_sizes: List[int], pad_divisor: int) -> int:
    if not bucket_sizes:
        return _ceil_to(max_hw, pad_divisor)
    for b in bucket_sizes:
        if max_hw <= int(b):
            return _ceil_to(int(b), pad_divisor) 
    # bigger than any bucket -> round up to divisor
    return _ceil_to(max_hw, pad_divisor)


class BucketBatchSampler(Sampler[List[int]]):
    """
    Groups indices by bucket (based on ROI crop size) and yields batches within each bucket.
    - This reduces padding waste vs. naive "pad-to-max-in-batch" with global shuffle.
    """
    def __init__(
        self,
        dataset: XRayRoiDataset,
        batch_size: int,
        bucket_sizes: List[int],
        pad_divisor: int = 32,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.bucket_sizes = [int(x) for x in bucket_sizes]
        self.pad_divisor = int(pad_divisor)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

        # Pre-build buckets
        # yaml에 사전정의된 사이즈로 바구니 배정
        self.bucket_to_indices: Dict[int, List[int]] = {}
        for i in range(len(dataset)):
            h, w = dataset.get_crop_hw(i)
            b = assign_bucket(max(h, w), self.bucket_sizes, self.pad_divisor)
            self.bucket_to_indices.setdefault(b, []).append(i)

        self._buckets = sorted(self.bucket_to_indices.keys())

    def __len__(self):
        total = 0
        for b in self._buckets:
            n = len(self.bucket_to_indices[b])
            total += n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
        return total

    def __iter__(self):
        # Shuffle per epoch
        buckets = list(self._buckets)
        if self.shuffle:
            random.shuffle(buckets)

        for b in buckets:
            idxs = list(self.bucket_to_indices[b])
            if self.shuffle:
                random.shuffle(idxs)

            # yield batches
            for i in range(0, len(idxs), self.batch_size):
                batch = idxs[i:i + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch


#서로 다른 크기의 ROI을 Batch로 합쳐주기 위해 padding해서 사각형으로만듬
def pad_collate_fn(batch, pad_value_img: float = 0.0, pad_value_mask: float = 0.0, pad_divisor: int = 32,):
    """
    batch: list of (image(C, H, W), mask(C, H, W), oh, ow)
    -> images_padded (B, C, Hmax, Wmax), masks_padded, sizes list[(oh,ow)]
    """
    images, masks, sizes = [], [], []
    max_h, max_w = 0, 0

    for img, msk, oh, ow in batch:
        images.append(img)
        masks.append(msk)
        sizes.append((int(oh), int(ow)))
        max_h = max(max_h, int(oh))
        max_w = max(max_w, int(ow))

    max_h = _ceil_to(max_h, pad_divisor)
    max_w = _ceil_to(max_w, pad_divisor)

    # pad to max in this batch (already bucketed, so max should be near bucket size)
    out_imgs = []
    out_msks = []
    for img, msk, (oh, ow) in zip(images, masks, sizes):
        pad_h = max_h - oh
        pad_w = max_w - ow
        if pad_h < 0 or pad_w < 0:
            raise RuntimeError("pad_collate_fn got negative pad. This should never happen.")
        # pad format: (left, right, top, bottom)
        img_p = F.pad(img, (0, pad_w, 0, pad_h), value=float(pad_value_img))
        msk_p = F.pad(msk, (0, pad_w, 0, pad_h), value=float(pad_value_mask))
        out_imgs.append(img_p)
        out_msks.append(msk_p)

    return torch.stack(out_imgs, 0), torch.stack(out_msks, 0), sizes


# -------------------------
# Metrics: dice
# -------------------------
def dice_coef(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    y_true, y_pred: (B, C, H, W) binary tensors
    returns: (B, C)
    """
    y_true_f = y_true.flatten(2)
    y_pred_f = y_pred.flatten(2)
    intersection = torch.sum(y_true_f * y_pred_f, -1)
    eps = 1e-4
    return (2.0 * intersection + eps) / (torch.sum(y_true_f, -1) + torch.sum(y_pred_f, -1) + eps)


# -------------------------
# Loss: main on subset channels + aux on others
# -------------------------
def build_roi_losses(cfg, subset_inds: List[int], other_weight: float):
    """
    main_loss: project custom criterion (e.g., focal_tversky_hd) on subset channels only
    aux_loss : BCEWithLogits on other channels (weak)
    """
    # build main criterion using existing loss builder
    main_criterion = L.build_criterion(
        loss_name=cfg.loss.name,
        pos_weight=cfg.loss.pos_weight,
        focal_alpha=cfg.loss.focal_alpha,
        focal_gamma=cfg.loss.focal_gamma,
        mix_weight=cfg.loss.mix_weight,
        boundary_kernel=cfg.loss.boundary_kernel,
        boundary_main_weight=cfg.loss.boundary_main_weight,
        boundary_loss_type=cfg.loss.boundary_loss_type,
        tversky_alpha=cfg.loss.tversky_alpha,
        tversky_beta=cfg.loss.tversky_beta,
        tversky_gamma=cfg.loss.tversky_gamma,
        hd_kernel=cfg.loss.hd_kernel,
        hd_max_dist=cfg.loss.hd_max_dist,
        hd_power=cfg.loss.hd_power,
        hd_threshold=cfg.loss.hd_threshold,
        hd_main_weight=cfg.loss.hd_main_weight,
    )

    # aux criterion: reduction mean over batch, channels, pixels
    aux_criterion = nn.BCEWithLogitsLoss()

    subset_inds_t = torch.tensor(subset_inds, dtype=torch.long)
    other_inds = [i for i in range(len(CLASSES)) if i not in subset_inds]
    other_inds_t = torch.tensor(other_inds, dtype=torch.long)

    return main_criterion, aux_criterion, subset_inds_t, other_inds_t, float(other_weight)


# -------------------------
# Validation (unpadded per-sample loss masking)
# -------------------------
@torch.no_grad()
def validate_roi(
    epoch: int,
    model: nn.Module,
    loader: DataLoader,
    main_criterion,
    aux_criterion,
    subset_inds_t: torch.Tensor,
    other_inds_t: torch.Tensor,
    other_weight: float,
    thr: float,
    roi_name: str,
    wandb_run=None,
    global_step: Optional[int] = None,
    use_amp: bool = True,
):
    model.eval()
    model.cuda()

    # move indices to GPU once
    subset_inds_t = subset_inds_t.cuda()
    other_inds_t = other_inds_t.cuda()

    all_dices = []
    total_loss = 0.0
    cnt = 0

    with torch.no_grad():
        for images, masks, sizes in tqdm(loader, desc=f"[val:{roi_name}] epoch {epoch}", total=len(loader)):
            images = images.cuda(non_blocking=True)
            masks = masks.cuda(non_blocking=True)

            # forward in autocast
            with autocast(enabled=use_amp):
                outputs = model(images)["out"]  # (B,C,H,W)

            B = outputs.size(0)

            # per-sample unpad -> loss
            # padding시킨 부분은 빼고 진짜 영역만 가져옴.
            for i in range(B):
                oh, ow = sizes[i]
                out_i = outputs[i:i+1, :, :oh, :ow]
                msk_i = masks[i:i+1, :, :oh, :ow]

                # Align output size to mask if needed
                if out_i.size(-2) != msk_i.size(-2) or out_i.size(-1) != msk_i.size(-1):
                    out_i = F.interpolate(
                        out_i,
                        size=msk_i.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                out_sub = out_i.index_select(1, subset_inds_t)
                msk_sub = msk_i.index_select(1, subset_inds_t)

                loss_main = main_criterion(out_sub, msk_sub)

                # other channels (weak)
                if other_weight > 0.0 and other_inds_t.numel() > 0:
                    out_oth = out_i.index_select(1, other_inds_t)
                    msk_oth = msk_i.index_select(1, other_inds_t)
                    loss_oth = aux_criterion(out_oth, msk_oth)
                    loss = loss_main + other_weight * loss_oth
                else:
                    loss = loss_main

                total_loss += float(loss.item())
                cnt += 1

                # Dice on subset (main target)
                prob_sub = torch.sigmoid(out_sub)
                pred_sub = (prob_sub > thr).float()
                dice = dice_coef(msk_sub, pred_sub)  # (1, Csub)
                all_dices.append(dice.detach().cpu())

    if not all_dices:
        avg_dice = 0.0
        dices_per_class = torch.zeros((len(subset_inds_t),), dtype=torch.float32)
    else:
        dices = torch.cat(all_dices, 0)  # (N, Csub)
        dices_per_class = torch.mean(dices, 0)
        avg_dice = float(torch.mean(dices_per_class).item())

    avg_loss = total_loss / max(cnt, 1)

    # Pretty print
    subset_class_names = [CLASSES[i] for i in subset_inds_t.tolist()]
    print("\n[Val] Subset Dice:")
    for c, d in zip(subset_class_names, dices_per_class):
        print(f"{c:<12}: {float(d.item()):.4f}")
    print(f"[Val] avg_subset_dice: {avg_dice:.4f} | avg_loss: {avg_loss:.5f}\n")

    if wandb_run is not None:
        step_for_log = int(global_step) if global_step is not None else int(epoch)
        metrics = {
            f"val/{roi_name}/avg_subset_dice": avg_dice,
            f"val/{roi_name}/loss": avg_loss,
            "epoch": int(epoch),
        }
        for c, d in zip(subset_class_names, dices_per_class):
            metrics[f"val/{roi_name}/dice_{c}"] = float(d.item())
        wandb_run.log(metrics, step=step_for_log)

    return avg_dice


# -------------------------
# Training loop (unpadded per-sample loss masking)
# -------------------------
def train_roi(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    main_criterion,
    aux_criterion,
    subset_inds_t: torch.Tensor,
    other_inds_t: torch.Tensor,
    other_weight: float,
    optimizer,
    scheduler,
    scheduler_name: str,
    num_epoch: int,
    val_every: int,
    saved_dir: str,
    exp_name: str,
    thr: float,
    roi_name: str,
    wandb_run=None,
    wandb_log_every: int = 25,
    cfg=None,
):
    print(f"Start ROI training: {roi_name}")
    os.makedirs(saved_dir, exist_ok=True)

    best_dice = 0.0
    model = model.cuda()

    # AMP settings (default True)
    use_amp = True
    if cfg is not None:
        rt = getattr(cfg, "roi_training", None)
        if rt is not None:
            use_amp = bool(getattr(rt, "amp", True))
    scaler = GradScaler(enabled=use_amp)

    # move indices to GPU once (avoid .to() inside loop)
    subset_inds_t = subset_inds_t.cuda()
    other_inds_t = other_inds_t.cuda()

    global_step = 0

    for epoch in range(num_epoch):
        model.train()
        epoch_loss_sum = 0.0
        epoch_cnt = 0

        for step, (images, masks, sizes) in enumerate(train_loader):
            images = images.cuda(non_blocking=True)
            masks = masks.cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                outputs = model(images)["out"]
                B = outputs.size(0)

                # accumulate per-sample loss (unpadded)
                # 배치 안에 사진을 한장씩 꺼내서 처리함!! (ROI크기가 다 다르므로)
                loss_sum = 0.0
                for i in range(B):
                    oh, ow = sizes[i]
                    out_i = outputs[i:i+1, :, :oh, :ow]
                    msk_i = masks[i:i+1, :, :oh, :ow]

                    if out_i.size(-2) != msk_i.size(-2) or out_i.size(-1) != msk_i.size(-1):
                        out_i = F.interpolate(
                            out_i,
                            size=msk_i.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )

                    out_sub = out_i.index_select(1, subset_inds_t)
                    msk_sub = msk_i.index_select(1, subset_inds_t)
                    loss_main = main_criterion(out_sub, msk_sub)

                    if other_weight > 0.0 and other_inds_t.numel() > 0:
                        out_oth = out_i.index_select(1, other_inds_t)
                        msk_oth = msk_i.index_select(1, other_inds_t)
                        loss_oth = aux_criterion(out_oth, msk_oth)
                        loss_i = loss_main + other_weight * loss_oth
                    else:
                        loss_i = loss_main

                    loss_sum = loss_sum + loss_i

                # mean over batch
                loss = loss_sum / max(B, 1)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_val = float(loss.item())
            epoch_loss_sum += loss_val
            epoch_cnt += 1
            global_step += 1

            # onecycle: step per iteration
            if scheduler is not None and scheduler_name == "onecycle":
                scheduler.step()

            # console log
            if (step + 1) % 25 == 0:
                print(
                    f'{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | '
                    f'ROI[{roi_name}] Epoch [{epoch+1}/{num_epoch}], '
                    f'Step [{step+1}/{len(train_loader)}], '
                    f'Loss: {loss_val:.4f}'
                )

            if wandb_run is not None and (global_step % int(wandb_log_every) == 0):
                lr = float(optimizer.param_groups[0].get("lr", 0.0))
                wandb_run.log(
                    {
                        f"train/{roi_name}/loss": loss_val,
                        f"train/{roi_name}/lr": lr,
                        "epoch": int(epoch + 1),
                    },
                    step=int(global_step),
                )

        # epoch-based schedulers
        if scheduler is not None and scheduler_name not in ["plateau", "onecycle"]:
            scheduler.step()

        if wandb_run is not None:
            avg_train_loss = epoch_loss_sum / max(epoch_cnt, 1)
            lr = float(optimizer.param_groups[0].get("lr", 0.0))
            wandb_run.log(
                {f"train/{roi_name}/epoch_loss": avg_train_loss, f"train/{roi_name}/lr": lr, "epoch": int(epoch + 1)},
                step=int(global_step),
            )

        # validation
        if (epoch + 1) % int(val_every) == 0:
            dice = validate_roi(
                epoch=epoch + 1,
                model=model,
                loader=val_loader,
                main_criterion=main_criterion,
                aux_criterion=aux_criterion,
                subset_inds_t=subset_inds_t,
                other_inds_t=other_inds_t,
                other_weight=other_weight,
                thr=thr,
                roi_name=roi_name,
                wandb_run=wandb_run,
                global_step=global_step,
                use_amp=use_amp,
            )

            # plateau scheduler needs metric
            if scheduler is not None and scheduler_name == "plateau":
                scheduler.step(dice)

            if best_dice < dice:
                print(f"[ROI:{roi_name}] Best epoch: {epoch + 1}, {best_dice:.4f} -> {dice:.4f}")
                best_dice = dice

                ckpt_name = f"{exp_name}_{roi_name}.pth"
                ckpt_path = os.path.join(saved_dir, ckpt_name)

                state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()

                torch.save(
                    {
                        "state_dict": state_dict,
                        "epoch": epoch + 1,
                        "best_dice": best_dice,
                        "roi_name": roi_name,
                        "model_name": str(cfg.model.name),
                        "num_classes": len(CLASSES),
                        # resume 위해서.
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "scaler": scaler.state_dict() if scaler is not None else None,
                    },
                    ckpt_path
                )

                print(f"Saved: {ckpt_path}")

                if wandb_run is not None:
                    wandb_run.log({f"val/{roi_name}/best_dice": float(best_dice)}, step=int(global_step))
                    wb_cfg = getattr(cfg.exp, "wandb", None) if cfg is not None else None
                    log_ckpt = bool(getattr(wb_cfg, "log_ckpt", True)) if wb_cfg is not None else True
                    if log_ckpt:
                        try:
                            wandb_run.save(ckpt_path)
                        except Exception:
                            pass


# -------------------------
# ROI cfg merge helper
# -------------------------
def select_roi_cfg(cfg, roi_name: str):
    key = "finger_roi_cfg" if roi_name == "finger" else "carpel_roi_cfg"
    roi_cfg = getattr(cfg, key, None)
    if roi_cfg is None:
        raise ValueError(
            f"Config must contain '{key}:' section. "
            f"Add it to yaml, even if you only override a few fields."
        )
    # Shallow merge: base cfg + roi_cfg overrides (roi_cfg can contain preprocess/aug/train/etc.)
    merged = OmegaConf.merge(cfg, roi_cfg)
    OmegaConf.resolve(merged)
    return merged


# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()
    base_cfg = load_cfg(args)

    #base위에 roi전용 cfg 덮어씀
    roi_name = str(args.roi).lower()
    cfg = select_roi_cfg(base_cfg, roi_name)

    # ROI subset indices
    subset_names = FINGER_SUBSET if roi_name == "finger" else CARPEL_SUBSET
    subset_inds = [CLASS2IND[n] for n in subset_names]

    # ROI training params
    roi_training = getattr(cfg, "roi_training", None)
    if roi_training is None:
        # allow cfg.roi_training at top-level
        roi_training = getattr(cfg, "roi_training", OmegaConf.create({}))

    other_weight = float(getattr(roi_training, "other_weight", 0.1))
    bucket_sizes = list(getattr(roi_training, "bucket_sizes", [256, 384, 512, 768, 1024, 1536]))
    pad_divisor = int(getattr(roi_training, "pad_divisor", 32))
    drop_last = bool(getattr(roi_training, "drop_last", True))
    num_workers = int(getattr(roi_training, "num_workers", 4))

    # data
    fold = int(cfg.data.fold)
    image_root = str(cfg.data.image_root)
    label_root = str(cfg.data.label_root)

    # ROI CSV
    roi_csv = str(getattr(cfg, "roi_csv", "")) if hasattr(cfg, "roi_csv") else ""
    if not roi_csv:
        roi_csv = str(getattr(getattr(cfg, "finger_roi_cfg" if roi_name == "finger" else "carpel_roi_cfg"), "roi_csv", "")) \
            if hasattr(cfg, "finger_roi_cfg" if roi_name == "finger" else "carpel_roi_cfg") else ""
    if not roi_csv:
        roi_csv = default_roi_csv_path(cfg)

    if not os.path.isfile(roi_csv):
        raise FileNotFoundError(f"ROI csv not found: {roi_csv}")

    # W&B
    wandb_run, wandb_log_every = maybe_init_wandb(cfg, args, roi_name)

    # transforms (reuse train.py style)
    # NOTE: ROI 전용 preprocess/aug preset은 yaml에서 분리해서 넣는 걸 권장 (resize는 가급적 피하기)
    pre_tf = Pre.build_preprocess(
        name=cfg.preprocess.name,
        input_size=int(cfg.infer.input_size),  # 일부 preset이 input_size를 요구할 수 있어 유지
    )
    aug_tf = Aug.build_transforms(cfg.aug.name)
    tf_train = A.Compose(pre_tf.transforms + aug_tf.transforms)
    tf_valid = pre_tf  # valid: image only

    # build datasets from ROI csv (split column already exists)
    train_samples = load_roi_samples(roi_csv, roi_name=roi_name, split="train", require_present=True)
    valid_samples = load_roi_samples(roi_csv, roi_name=roi_name, split="valid", require_present=True)

    print(f"[ROI:{roi_name}] roi_csv={roi_csv}")
    print(f"[ROI:{roi_name}] train_samples={len(train_samples)} valid_samples={len(valid_samples)}")

    train_dataset = XRayRoiDataset(train_samples, image_root, label_root, is_train=True, transforms=tf_train)
    valid_dataset = XRayRoiDataset(valid_samples, image_root, label_root, is_train=False, transforms=tf_valid)

    # loaders (Bucket + Pad)
    batch_size = int(cfg.train.batch_size)
    train_batch_sampler = BucketBatchSampler(
        dataset=train_dataset,
        batch_size=batch_size,
        bucket_sizes=bucket_sizes,
        pad_divisor=pad_divisor,
        shuffle=True,
        drop_last=drop_last,
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_sampler=train_batch_sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=partial(pad_collate_fn, pad_divisor=pad_divisor),
    )

    valid_loader = DataLoader(
        dataset=valid_dataset,
        batch_size=max(1, min(4, batch_size)),  # ROI valid는 padding 부담이 커서 작은 배치 권장
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=partial(pad_collate_fn, pad_divisor=pad_divisor),
    )

    # model (same num_classes = full channels; we will only compute main loss on subset)
    model = load_model(
        model_name=cfg.model.name,
        num_classes=len(CLASSES),
        pretrained=cfg.model.pretrained,
    )

    if wandb_run is not None:
        wb_cfg = getattr(cfg.exp, "wandb", None)
        if wb_cfg is not None and bool(getattr(wb_cfg, "watch", False)):
            try:
                wandb.watch(model, log="all", log_freq=int(getattr(wb_cfg, "watch_log_freq", 100)))
            except Exception:
                pass

    # losses
    main_criterion, aux_criterion, subset_inds_t, other_inds_t, other_weight = build_roi_losses(
        cfg=cfg,
        subset_inds=subset_inds,
        other_weight=other_weight,
    )

    # optimizer/scheduler (reuse project builders)
    optimizer = Opt.build_optimizer(
        opt_name=cfg.optimizer.name,
        params=model.parameters(),
        lr=float(cfg.optimizer.lr),
        weight_decay=float(cfg.optimizer.weight_decay),
        momentum=float(cfg.optimizer.momentum),
    )

    use_amp = bool(getattr(cfg.roi_training, "amp", True))
    scaler = GradScaler(enabled=use_amp)

    steps_per_epoch = len(train_loader)
    scheduler = Sch.build_scheduler(
        sched_name=cfg.scheduler.name,
        optimizer=optimizer,
        epochs=int(cfg.train.epochs),
        steps_per_epoch=steps_per_epoch,
        gamma=cfg.scheduler.gamma,
        step_size=cfg.scheduler.step_size,
        milestones=cfg.scheduler.milestones,
        min_lr=cfg.scheduler.min_lr,
        t_max=cfg.scheduler.t_max,
        t0=cfg.scheduler.t0,
        t_mult=cfg.scheduler.t_mult,
        max_lr=cfg.scheduler.max_lr,
        pct_start=cfg.scheduler.pct_start,
        div_factor=cfg.scheduler.div_factor,
        final_div_factor=cfg.scheduler.final_div_factor,
        patience=cfg.scheduler.patience,
        factor=cfg.scheduler.factor,
        mode=cfg.scheduler.plateau_mode,
    )

    # train
    saved_dir = "checkpoints"
    exp_name = str(cfg.exp.name)
    thr = float(cfg.infer.thr)

    train_roi(
        model=model,
        train_loader=train_loader,
        val_loader=valid_loader,
        main_criterion=main_criterion,
        aux_criterion=aux_criterion,
        subset_inds_t=subset_inds_t,
        other_inds_t=other_inds_t,
        other_weight=other_weight,
        optimizer=optimizer,
        scheduler=scheduler,
        scheduler_name=str(cfg.scheduler.name),
        num_epoch=int(cfg.train.epochs),
        val_every=int(cfg.train.val_every),
        saved_dir=saved_dir,
        exp_name=exp_name,
        thr=thr,
        roi_name=roi_name,
        wandb_run=wandb_run,
        wandb_log_every=int(wandb_log_every),
        cfg=cfg,
    )

    if wandb_run is not None:
        try:
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
