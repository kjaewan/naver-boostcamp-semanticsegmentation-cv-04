##############################
# config 파일 불러와서 validation에 대한 CSV파일 생성.
# 여기서 생성한 CSV파일은 calc_metric_by_CSV.py에서 입력으로 활용
##############################

import os
import argparse
import importlib
from collections import OrderedDict

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from omegaconf import OmegaConf
import utils.preprocessing as Pre


# -----------------------------
# Config
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to yaml config")
    return p.parse_args()


def load_cfg(args):
    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    return cfg


ARGS = parse_args()
FULL_CFG = load_cfg(ARGS)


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
IND2CLASS = {v: k for k, v in CLASS2IND.items()}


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
# Split loader
# -----------------------------
def load_val_list_from_split_dir(split_dir: str, fold: int):
    """
    Train.py와 동일한 split CSV 포맷을 사용.
    - 파일: <split_dir>/split_fold{fold}.csv
    - 컬럼: ["split", "image_rel", ...]
    - valid split: split == "valid"
    반환: valid_images (image_rel 리스트)
    """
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
# Dataset
# -----------------------------
class XRayValInferenceDataset(Dataset):
    def __init__(self, image_root: str, filenames, transforms=None):
        self.image_root = image_root
        self.filenames = np.array(sorted(filenames))
        self.transforms = transforms

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        rel_or_name = self.filenames[idx]
        image_path = os.path.join(self.image_root, rel_or_name)

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {image_path}")

        image = image.astype(np.float32) / 255.0

        if self.transforms is not None:
            out = self.transforms(image=image)
            image = out["image"]

        image = image.transpose(2, 0, 1)
        image = torch.from_numpy(image).float()

        return image, rel_or_name


# -----------------------------
# Model build + checkpoint load (state_dict 지원)
# -----------------------------
def build_model_from_cfg(cfg):
    """
    학습 때와 동일한 방식으로 모델을 생성해야 함.
    - src/models/<cfg.model.name>.py 안에 build_model(num_classes, pretrained) 존재 가정
    """
    model_name = str(cfg.model.name)
    pretrained = bool(getattr(cfg.model, "pretrained", False))
    num_classes = len(CLASSES)

    module = importlib.import_module(f"src.models.{model_name}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"src/models/{model_name}.py must define build_model(num_classes, pretrained, **kwargs)")
    
    kwargs = {}
    for k, v in cfg.model.items():
        if k == "name":
            continue
        kwargs[k] = v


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
        # dict 자체가 state_dict인지 확인
        if len(loaded) > 0 and all(torch.is_tensor(v) for v in loaded.values()):
            return loaded
    return None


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
    """
    모든 key 앞에 prefix를 붙임
    """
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
    #    - 모델이 'model.xxx'를 기대하는데 ckpt가 'xxx'면 붙여야 함
    #    - 반대로 ckpt가 'model.xxx'인데 모델은 'xxx'면 strip 해야 함
    if model_expects("model.") and not sd_has("model."):
        sd = _maybe_add_prefix(sd, "model.")
    elif (not model_expects("model.")) and sd_has("model."):
        sd = _maybe_strip_prefix(sd, "model.", ratio_thr=0.5)

    return sd


# =============================
# load_model_from_ckpt (replace yours with this)
# =============================
def load_model_from_ckpt(ckpt_path: str, device: torch.device, cfg):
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

    # 모델을 먼저 만들고, 모델 키에 맞춰 sd remap
    model = build_model_from_cfg(cfg).to(device)
    sd = remap_state_dict_to_model(sd, model)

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
# Inference
# -----------------------------
@torch.no_grad()
def infer_to_csv(model, loader, output_size: int, thr: float, device: torch.device):
    model.eval()

    rles = []
    filename_and_class = []

    for images, image_names in tqdm(loader, total=len(loader)):
        images = images.to(device, non_blocking=True)

        outputs = model(images)

        if isinstance(outputs, dict):
            outputs = outputs.get("out", next(iter(outputs.values())))
        elif isinstance(outputs, (list, tuple)):
            outputs = outputs[0]

        outputs = F.interpolate(outputs, size=(output_size, output_size), mode="bilinear", align_corners=False)

        probs = torch.sigmoid(outputs)
        preds = (probs > thr).detach().cpu().numpy().astype(np.uint8)

        for pred, image_name in zip(preds, image_names):
            for c, segm in enumerate(pred):
                rles.append(encode_mask_to_rle(segm))
                filename_and_class.append(f"{IND2CLASS[c]}_{image_name}")

    classes, filenames = zip(*[x.split("_", 1) for x in filename_and_class])
    image_name = [os.path.basename(f) for f in filenames]

    df = pd.DataFrame({
        "image_name": image_name,
        "class": classes,
        "rle": rles,
    })

    probs = torch.sigmoid(outputs)
    print("probs min/max:", probs.min().item(), probs.max().item())
    print("pred positive ratio:", (probs > thr).float().mean().item())
    return df


# -----------------------------
# Main
# -----------------------------
def main():
    split_dir = FULL_CFG.data.split_dir
    fold = int(FULL_CFG.data.fold)

    infer_cfg = FULL_CFG.infer
    batch_size = int(infer_cfg.batch_size)
    num_workers = int(infer_cfg.num_workers)
    thr = float(infer_cfg.thr)
    input_size = int(infer_cfg.input_size)
    output_size = int(infer_cfg.output_size)

    image_root = str(getattr(FULL_CFG.data, "image_root", "data/train/DCM"))

    # Checkpoint
    ckpt_path = os.path.join("checkpoints", f"{FULL_CFG.exp.name}.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script assumes GPU inference.")
    device = torch.device("cuda")

    # Load val files
    val_files = load_val_list_from_split_dir(split_dir, fold)

    # Build dataset/loader
    pre_tf = Pre.build_preprocess(
        name=FULL_CFG.preprocess.name,
        input_size=input_size,
    )

    ds = XRayValInferenceDataset(image_root=image_root, filenames=val_files, transforms=pre_tf)

    loader = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # Load model and infer
    model = load_model_from_ckpt(ckpt_path, device, cfg=FULL_CFG)
    df = infer_to_csv(model, loader, output_size=output_size, thr=thr, device=device)

    out_path = f"val_output_{FULL_CFG.exp.name}_fold{fold}.csv"
    df.to_csv(out_path, index=False)
    print(f"[DONE] {out_path} 생성완료")


if __name__ == "__main__":
    main()
