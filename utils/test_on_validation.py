##############################
#config 파일 불러와서 validation에 대한 CSV파일 생성.
#여기서 생성한 CSV파일은 calc_metric_by_CSV.py에서 입력으로 활용
##############################

import os
import json
import argparse

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import albumentations as A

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

    # 필수 컬럼 체크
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

        # If split json stores only basename, join directly.
        # If it stores relative path, join also works.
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

        # Keep original filename field for CSV id creation
        return image, rel_or_name


# -----------------------------
# Model load helper
# -----------------------------
def load_model_from_ckpt(ckpt_path: str, device: torch.device):
    loaded = torch.load(ckpt_path, map_location=device)

    # Case 1) Entire model was saved
    if isinstance(loaded, torch.nn.Module):
        return loaded.to(device)

    # Case 2) dict with "model" as nn.Module
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], torch.nn.Module):
        return loaded["model"].to(device)

    # state_dict-only is not supported here without model definition
    if isinstance(loaded, dict) and ("state_dict" in loaded or "model_state_dict" in loaded):
        raise ValueError(
            "Checkpoint looks like state_dict 형태입니다.\n"
            "이 스크립트는 torch.save(model, ...) 형태(모델 전체 저장)를 기준으로 작성되었습니다.\n"
            "state_dict 저장이라면, 모델 생성 코드 + load_state_dict 로직을 추가해야 합니다."
        )

    raise ValueError(f"Unsupported checkpoint object: {type(loaded)}")


# -----------------------------
# Inference
# -----------------------------
@torch.no_grad()
def infer_to_csv(model, loader, output_size: int, thr: float):
    model.eval()

    rles = []
    filename_and_class = []

    for images, image_names in tqdm(loader, total=len(loader)):
        images = images.cuda(non_blocking=True)

        # logits: [B, C, h, w]
        outputs = model(images)

        if isinstance(outputs, (dict,)):
            outputs = outputs.get("out", next(iter(outputs.values())))
        elif isinstance(outputs, (list, tuple)):
            outputs = outputs[0]  # first is usually main logits
        # now outputs should be a Tensor
        outputs = F.interpolate(outputs, size=output_size, mode="bilinear", align_corners=False)

        outputs = F.interpolate(
            outputs, size=(output_size, output_size),
            mode="bilinear", align_corners=False
        )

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
    return df


# -----------------------------
# Main
# -----------------------------
def main():
    # Read from yaml
    split_dir = FULL_CFG.data.split_dir
    fold = FULL_CFG.data.fold

    infer_cfg = FULL_CFG.infer
    batch_size = int(infer_cfg.batch_size)
    num_workers = int(infer_cfg.num_workers)
    thr = float(infer_cfg.thr)
    input_size = int(infer_cfg.input_size)
    output_size = int(infer_cfg.output_size)

    image_root = "data/train/DCM"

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
    model = load_model_from_ckpt(ckpt_path, device).cuda()
    df = infer_to_csv(model, loader, output_size=output_size, thr=thr)

    out_path = f"val_output_{FULL_CFG.exp.name}_fold{fold}.csv"
    df.to_csv(out_path, index=False)
    print(f"[DONE] {out_path} 생성완료")


if __name__ == "__main__":
    main()