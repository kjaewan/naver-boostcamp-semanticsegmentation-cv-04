#CSV파일로 변환하는 과정 포함.
#TTA 포함

import os
import json
import random
import datetime
from functools import partial

# external library
import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.model_selection import GroupKFold
import albumentations as A

# torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models


# 추가
import sys
import argparse
from omegaconf import OmegaConf
from utils.TTA import predict_with_tta
import utils.preprocessing as Pre
import importlib
from collections import OrderedDict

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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to yaml config")
    p.add_argument("--opts", nargs="*", default=[], help="Override config, e.g. infer.model=xxx tta.enabled=true")
    return p.parse_args()


def load_cfg(args):
    cfg = OmegaConf.load(args.config)
    if args.opts:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.opts))
    OmegaConf.resolve(cfg)
    return cfg

ARGS = parse_args()
FULL_CFG = load_cfg(ARGS)

CFG = FULL_CFG.infer          # inference 관련 설정
TTA_CFG = getattr(FULL_CFG, "tta", None)


SAVED_DIR = "checkpoints"

#모델 진짜 checkpoint에 있는지 검사
ckpt_path = os.path.join(SAVED_DIR, f"{FULL_CFG.exp.name}.pth")
if not os.path.isfile(ckpt_path):
    raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")


def build_model_from_cfg(full_cfg):
    """
    train.py에서 쓰던 방식과 동일하게 모델을 생성해야 함.
    예: src/models/<model_name>.py 안의 build_model(num_classes, pretrained)
    """
    model_name = str(full_cfg.model.name)
    pretrained = bool(getattr(full_cfg.model, "pretrained", False))
    num_classes = len(CLASSES)

    module = importlib.import_module(f"src.models.{model_name}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"src/models/{model_name}.py must define build_model(num_classes, pretrained, **kwargs)")
    return module.build_model(num_classes=num_classes, pretrained=pretrained)


def _extract_state_dict(loaded):
    # dict 안에 state_dict가 들어있는 경우
    if isinstance(loaded, dict):
        if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
            return loaded["state_dict"]
        if "model_state_dict" in loaded and isinstance(loaded["model_state_dict"], dict):
            return loaded["model_state_dict"]
        # dict 자체가 state_dict인 경우(키가 파라미터명이고 값이 텐서)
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


def load_model_from_ckpt_state_dict(ckpt_path: str, full_cfg, device: torch.device):
    loaded = torch.load(ckpt_path, map_location="cpu")

    # (호환) 혹시 예전 방식(모델 객체) 저장이면 그대로 처리
    if isinstance(loaded, nn.Module):
        return loaded.to(device)

    # (호환) dict 안에 model 객체가 들어있는 경우
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], nn.Module):
        return loaded["model"].to(device)

    sd = _extract_state_dict(loaded)
    if sd is None:
        raise ValueError(f"Checkpoint is not a supported state_dict format: {type(loaded)}")

    sd = _strip_prefix(sd, "module.")
    sd = _strip_prefix(sd, "model.")

    model = build_model_from_cfg(full_cfg).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)

    if missing or unexpected:
        print("[WARN] load_state_dict(strict=False) 결과:")
        if missing:
            print("  - Missing keys:", missing[:20], ("..." if len(missing) > 20 else ""))
        if unexpected:
            print("  - Unexpected keys:", unexpected[:20], ("..." if len(unexpected) > 20 else ""))

    return model



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model_from_ckpt_state_dict(ckpt_path, FULL_CFG, device)

IMAGE_ROOT = FULL_CFG.data.image_root

pngs = {
    os.path.relpath(os.path.join(root, fname), start=IMAGE_ROOT)
    for root, _dirs, files in os.walk(IMAGE_ROOT)
    for fname in files
    if os.path.splitext(fname)[1].lower() == ".png"
}





# mask map으로 나오는 인퍼런스 결과를 RLE로 인코딩 합니다.
def encode_mask_to_rle(mask):
    '''
    mask: numpy array binary mask 
    1 - mask 
    0 - background
    Returns encoded run length 
    '''
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


# RLE로 인코딩된 결과를 mask map으로 복원합니다.
def decode_rle_to_mask(rle, height, width):
    s = rle.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
    starts -= 1
    ends = starts + lengths
    img = np.zeros(height * width, dtype=np.uint8)
    
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    
    return img.reshape(height, width)

def _print_tta_cfg(tta_cfg):
    # No TTA config
    if tta_cfg is None:
        print("[TTA] Config not found -> TTA disabled")
        return

    # OmegaConf / dict 모두 대응
    def _get(key, default=None):
        if isinstance(tta_cfg, dict):
            return tta_cfg.get(key, default)
        return getattr(tta_cfg, key, default)

    enabled = bool(_get("enabled", False))
    if not enabled:
        print("[TTA] disabled (tta.enabled=false)")
        return

    hflip = bool(_get("hflip", False))
    vflip = bool(_get("vflip", False))
    scales = _get("scales", None)
    average = _get("average", "logits")

    # scales 정리
    if not scales:
        scales_str = "base(input_size)"
        n_scales = 1
    else:
        scales_str = str(list(scales))
        n_scales = len(scales)

    # 적용되는 변환 목록 만들기
    transforms = ["identity"]
    if hflip:
        transforms.append("hflip")
    if vflip:
        transforms.append("vflip")

    n_tta = n_scales * len(transforms)

    print("[TTA] enabled")
    print(f"      transforms: {', '.join(transforms)}")
    print(f"      scales: {scales_str}")
    print(f"      average: {average}")
    print(f"      total forward passes per image: {n_tta} (= {n_scales} scales × {len(transforms)} transforms)")


class XRayInferenceDataset(Dataset):
    def __init__(self, transforms=None):
        _filenames = pngs
        _filenames = np.array(sorted(_filenames))
        
        self.filenames = _filenames
        self.transforms = transforms
    
    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, item):
        image_name = self.filenames[item]
        image_path = os.path.join(IMAGE_ROOT, image_name)
        
        image = cv2.imread(image_path)
        image = image.astype(np.float32) / 255.0
        
        if self.transforms is not None:
            inputs = {"image": image}
            result = self.transforms(**inputs)
            image = result["image"]

        # to tenser will be done later
        image = image.transpose(2, 0, 1)  
        
        image = torch.from_numpy(image).float()
            
        return image, image_name
    

def test(model, data_loader, thr=0.5, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = model.to(device)
    model.eval()

    rles = []
    filename_and_class = []
    with torch.no_grad():
        n_class = len(CLASSES)

        for step, (images, image_names) in tqdm(enumerate(data_loader), total=len(data_loader)):
            images = images.to(device, non_blocking=True)    
            outputs = predict_with_tta(model, images, TTA_CFG)
            
            outputs = F.interpolate(outputs, size=(CFG.output_size, CFG.output_size), mode="bilinear")
            outputs = torch.sigmoid(outputs)
            outputs = (outputs > thr).detach().cpu().numpy()
            
            for output, image_name in zip(outputs, image_names):
                for c, segm in enumerate(output):
                    rle = encode_mask_to_rle(segm)
                    rles.append(rle)
                    filename_and_class.append(f"{IND2CLASS[c]}_{image_name}")
                
    return rles, filename_and_class
    


def main():
    print(f"Test이미지 개수: {len(pngs)}")

    pre_tf = Pre.build_preprocess(
        name=FULL_CFG.preprocess.name,
        input_size=int(FULL_CFG.infer.input_size),
    )

    #여기서는 전처리만
    #TTA는 test()의 predict_with_tta()을 통해 진행
    test_dataset = XRayInferenceDataset(transforms=pre_tf)

    _print_tta_cfg(TTA_CFG)

    test_loader = DataLoader(
        dataset=test_dataset, 
        batch_size=CFG.batch_size,
        shuffle=False,
        num_workers=CFG.num_workers,
        drop_last=False
    )

    rles, filename_and_class = test(model, test_loader, thr=CFG.thr, device=device)


    classes, filename = zip(*[x.split("_") for x in filename_and_class])

    image_name = [os.path.basename(f) for f in filename]

    df = pd.DataFrame({
        "image_name": image_name,
        "class": classes,
        "rle": rles,
    })

    df.to_csv(f"output_{FULL_CFG.exp.name}.csv", index=False)

    print(f"output_{FULL_CFG.exp.name}.csv 생성완료")



if __name__ == "__main__":
    main()