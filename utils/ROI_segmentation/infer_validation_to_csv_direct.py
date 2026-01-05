##############################
# Direct inference on validation set -> pred CSV
# - No logitmap saving (fast)
# - Optional ROI ensemble (finger/carpel): crop -> roi model -> paste-back -> add to base logits
# Output CSV format: ["image_name", "class", "rle"] (same as your current script)
##############################

import os
import argparse
from typing import Dict, Tuple, List, Optional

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

FINGER_SUBSET = [
    'finger-1','finger-2','finger-4','finger-5','finger-8',
    'finger-9','finger-12','finger-13','finger-16','finger-17'
]
CARPEL_SUBSET = [
    'Trapezium','Trapezoid','Capitate','Hamate',
    'Scaphoid','Lunate','Triquetrum','Pisiform'
]
FINGER_INDS = torch.tensor([CLASS2IND[c] for c in FINGER_SUBSET], dtype=torch.long)
CARPEL_INDS = torch.tensor([CLASS2IND[c] for c in CARPEL_SUBSET], dtype=torch.long)


# -----------------------------
# Args / Config
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="path to yaml config")

    # output
    p.add_argument("--out_csv", type=str, required=True, help="output CSV path")

    # ROI ensemble switches
    p.add_argument("--use_finger", action="store_true", help="use finger ROI model ensemble")
    p.add_argument("--use_carpel", action="store_true", help="use carpel ROI model ensemble")
    p.add_argument("--alpha_finger", type=float, default=0.7, help="scale for finger ROI logits")
    p.add_argument("--alpha_carpel", type=float, default=0.7, help="scale for carpel ROI logits")

    # optional overrides
    p.add_argument("--image_root", type=str, default=None, help="override cfg.data.image_root")
    p.add_argument("--split_dir", type=str, default=None, help="override cfg.data.split_dir")
    p.add_argument("--roi_csv", type=str, default=None, help="override ROI CSV path (roi_fold{fold}.csv)")

    # optional checkpoint overrides
    p.add_argument("--base_ckpt", type=str, default=None, help="override base checkpoint")
    p.add_argument("--finger_ckpt", type=str, default=None, help="override finger ROI checkpoint")
    p.add_argument("--carpel_ckpt", type=str, default=None, help="override carpel ROI checkpoint")

    # speed options
    p.add_argument("--amp", action="store_true", help="use autocast fp16 for faster inference")
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu (cpu is not recommended)")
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
# Split loader (same as your script)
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
# ROI CSV loader
# -----------------------------
def load_roi_map(roi_csv: str) -> Dict[str, Dict[str, int]]:
    """
    Expected columns (from your make_roi_from_gt.py output):
      image_rel,
      finger_present,finger_x1,finger_y1,finger_x2,finger_y2,
      carpal_present,carpal_x1,carpal_y1,carpal_x2,carpal_y2
    """
    if not os.path.isfile(roi_csv):
        raise FileNotFoundError(f"ROI CSV not found: {roi_csv}")

    df = pd.read_csv(roi_csv)
    req = [
        "image_rel",
        "finger_present","finger_x1","finger_y1","finger_x2","finger_y2",
        "carpal_present","carpal_x1","carpal_y1","carpal_x2","carpal_y2",
    ]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in ROI CSV: {missing}\ncolumns={list(df.columns)}")

    mp = {}
    for _, r in df.iterrows():
        rel = str(r["image_rel"])
        mp[rel] = {
            "finger_present": int(r["finger_present"]),
            "finger_x1": int(r["finger_x1"]), "finger_y1": int(r["finger_y1"]),
            "finger_x2": int(r["finger_x2"]), "finger_y2": int(r["finger_y2"]),
            "carpal_present": int(r["carpal_present"]),
            "carpal_x1": int(r["carpal_x1"]), "carpal_y1": int(r["carpal_y1"]),
            "carpal_x2": int(r["carpal_x2"]), "carpal_y2": int(r["carpal_y2"]),
        }
    return mp


# -----------------------------
# Dataset (return raw image for both base and ROI cropping)
# -----------------------------
class XRayValRawDataset(Dataset):
    """
    Return:
      image_np: float32 HWC in [0,1]
      rel:      image_rel path string
      orig_hw:  (H, W)
    """
    def __init__(self, image_root: str, filenames: List[str]):
        self.image_root = image_root
        self.filenames = np.array(sorted(filenames))

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        rel = str(self.filenames[idx])
        path = os.path.join(self.image_root, rel)

        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Image not found or unreadable: {path}")

        H, W = img.shape[:2]
        img = img.astype(np.float32) / 255.0
        return img, rel, (H, W)


def raw_collate(batch):
    """
    Keep numpy arrays as-is (no stacking to torch automatically).
    """
    imgs, rels, hws = zip(*batch)
    return list(imgs), list(rels), list(hws)


# -----------------------------
# Model load helper (same style as your script)
# -----------------------------
def load_model_from_ckpt(ckpt_path: str, device: torch.device):
    loaded = torch.load(ckpt_path, map_location=device)

    # Case 1) Entire model was saved
    if isinstance(loaded, torch.nn.Module):
        return loaded.to(device)

    # Case 2) dict with "model" as nn.Module
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], torch.nn.Module):
        return loaded["model"].to(device)

    # state_dict-only not supported without model def
    if isinstance(loaded, dict) and ("state_dict" in loaded or "model_state_dict" in loaded):
        raise ValueError(
            "Checkpoint looks like state_dict 형태입니다.\n"
            "이 스크립트는 torch.save(model, ...) 형태(모델 전체 저장)를 기준으로 작성되었습니다.\n"
            "state_dict 저장이라면, 모델 생성 코드 + load_state_dict 로직을 추가해야 합니다."
        )

    raise ValueError(f"Unsupported checkpoint object: {type(loaded)}")


# -----------------------------
# Helpers
# -----------------------------
def to_chw_tensor(img_hwc: np.ndarray) -> torch.Tensor:
    """
    Convert HWC float32 [0,1] -> CHW torch float32.
    """
    t = torch.from_numpy(img_hwc.transpose(2, 0, 1)).float()
    return t


def run_model_get_logits(model, x: torch.Tensor) -> torch.Tensor:
    """
    Normalize different model outputs to a tensor logits [B,C,H,W].
    """
    out = model(x)
    if isinstance(out, dict):
        out = out.get("out", next(iter(out.values())))
    elif isinstance(out, (list, tuple)):
        out = out[0]
    return out


def pad_to_max_hw(tensors: List[torch.Tensor]) -> Tuple[torch.Tensor, List[Tuple[int,int]]]:
    """
    Pad CHW tensors to (Hmax,Wmax) and stack.
    Return:
      stacked: (B,3,Hmax,Wmax)
      sizes:   list of original (H,W) before pad
    """
    sizes = [(int(t.shape[-2]), int(t.shape[-1])) for t in tensors]
    Hmax = max(h for h, _ in sizes)
    Wmax = max(w for _, w in sizes)

    padded = []
    for t, (h, w) in zip(tensors, sizes):
        pad_h = Hmax - h
        pad_w = Wmax - w
        padded.append(F.pad(t, (0, pad_w, 0, pad_h), mode="constant", value=0.0))
    return torch.stack(padded, dim=0), sizes


def paste_roi_logits_to_canvas(
    roi_logits_crop: torch.Tensor,  # (C, h, w) crop logits
    bbox_xyxy: Tuple[int,int,int,int],  # (x1,y1,x2,y2) in original image coord
    orig_hw: Tuple[int,int],  # (H,W) original image
    output_size: int,
    subset_inds: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Paste ROI crop logits into a full canvas (C, output_size, output_size) using bbox mapping.
    - bbox is defined on original image coordinates.
    - canvas is defined on output_size coordinates.
    - subset_inds: if given, only these channels will be pasted (others remain 0).
    """
    H, W = orig_hw
    x1, y1, x2, y2 = bbox_xyxy

    # Scale bbox from original size -> output canvas size
    sx = output_size / float(W)
    sy = output_size / float(H)
    X1 = int(round(x1 * sx))
    Y1 = int(round(y1 * sy))
    X2 = int(round(x2 * sx))
    Y2 = int(round(y2 * sy))

    # Clamp
    X1 = max(0, min(X1, output_size - 1))
    Y1 = max(0, min(Y1, output_size - 1))
    X2 = max(X1 + 1, min(X2, output_size))
    Y2 = max(Y1 + 1, min(Y2, output_size))

    # Resize crop logits to bbox size in canvas
    crop = roi_logits_crop.unsqueeze(0)  # (1,C,h,w)
    crop = F.interpolate(crop, size=(Y2 - Y1, X2 - X1), mode="bilinear", align_corners=False)
    crop = crop.squeeze(0)  # (C, hb, wb)

    canvas = torch.zeros((len(CLASSES), output_size, output_size), dtype=crop.dtype)

    if subset_inds is None:
        canvas[:, Y1:Y2, X1:X2] = crop
    else:
        inds = subset_inds.tolist()
        for c in inds:
            canvas[c, Y1:Y2, X1:X2] = crop[c, :, :]

    return canvas


# -----------------------------
# Main inference (direct to CSV)
# -----------------------------
@torch.no_grad()
def infer_val_direct_to_csv(
    base_model,
    roi_finger_model,
    roi_carpel_model,
    loader: DataLoader,
    base_tf,
    finger_tf,
    carpel_tf,
    roi_map: Optional[dict],
    output_size: int,
    thr: float,
    use_finger: bool,
    use_carpel: bool,
    alpha_finger: float,
    alpha_carpel: float,
    amp: bool,
    device: torch.device,
) -> pd.DataFrame:
    base_model.eval()

    if use_finger and roi_finger_model is None:
        raise ValueError("use_finger=True but roi_finger_model is None")
    if use_carpel and roi_carpel_model is None:
        raise ValueError("use_carpel=True but roi_carpel_model is None")
    if (use_finger or use_carpel) and roi_map is None:
        raise ValueError("ROI ensemble requires roi_map (roi_fold CSV).")

    if use_finger:
        roi_finger_model.eval()
    if use_carpel:
        roi_carpel_model.eval()

    rles: List[str] = []
    classes: List[str] = []
    image_names: List[str] = []

    # Keep subset indices on CPU; we will use them for paste selection
    finger_subset_inds = FINGER_INDS
    carpel_subset_inds = CARPEL_INDS

    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" else torch.cpu.amp.autocast

    for imgs_np, rels, hws in tqdm(loader, total=len(loader)):
        # -----------------------------
        # Base preprocess -> tensor batch
        # -----------------------------
        base_tensors = []
        for img_np in imgs_np:
            # Apply Albumentations preprocess (same as your pipeline)
            out = base_tf(image=img_np) if base_tf is not None else {"image": img_np}
            base_img = out["image"]
            base_tensors.append(to_chw_tensor(base_img))
        base_batch = torch.stack(base_tensors, dim=0).to(device, non_blocking=True)

        # -----------------------------
        # Base forward -> logits canvas
        # -----------------------------
        with autocast_ctx(enabled=bool(amp)):
            base_logits = run_model_get_logits(base_model, base_batch)  # (B,C,h,w)

        base_logits = F.interpolate(base_logits, size=(output_size, output_size), mode="bilinear", align_corners=False)

        # -----------------------------
        # ROI finger forward (optional) -> paste-back -> add
        # -----------------------------
        if use_finger and alpha_finger != 0.0:
            finger_crops = []
            finger_meta = []  # (present, bbox_xyxy, orig_hw)
            for img_np, rel, (H, W) in zip(imgs_np, rels, hws):
                info = roi_map.get(rel, None)
                if info is None or int(info["finger_present"]) == 0:
                    # Dummy crop; will not be pasted
                    finger_crops.append(torch.zeros(3, 1, 1, dtype=torch.float32))
                    finger_meta.append((0, (0, 0, 1, 1), (H, W)))
                    continue

                x1, y1, x2, y2 = int(info["finger_x1"]), int(info["finger_y1"]), int(info["finger_x2"]), int(info["finger_y2"])
                x1 = max(0, min(x1, W - 1))
                y1 = max(0, min(y1, H - 1))
                x2 = max(x1 + 1, min(x2, W))
                y2 = max(y1 + 1, min(y2, H))

                crop_np = img_np[y1:y2, x1:x2, :]
                out = finger_tf(image=crop_np) if finger_tf is not None else {"image": crop_np}
                crop_img = out["image"]
                finger_crops.append(to_chw_tensor(crop_img))
                finger_meta.append((1, (x1, y1, x2, y2), (H, W)))

            finger_padded, finger_sizes = pad_to_max_hw(finger_crops)
            finger_padded = finger_padded.to(device, non_blocking=True)

            with autocast_ctx(enabled=bool(amp)):
                finger_logits = run_model_get_logits(roi_finger_model, finger_padded)  # (B,C,Hpad,Wpad)

            # Unpad per-sample, paste-back to canvas, add to base logits
            for i in range(finger_logits.size(0)):
                present, bbox, orig_hw = finger_meta[i]
                if present == 0:
                    continue
                ch, cw = finger_sizes[i]
                crop_logits_i = finger_logits[i, :, :ch, :cw].float().detach().cpu()  # (C,ch,cw) on CPU

                roi_canvas = paste_roi_logits_to_canvas(
                    roi_logits_crop=crop_logits_i,
                    bbox_xyxy=bbox,
                    orig_hw=orig_hw,
                    output_size=output_size,
                    subset_inds=finger_subset_inds,  # paste only subset channels
                ).to(device, non_blocking=True)

                base_logits[i] = base_logits[i] + float(alpha_finger) * roi_canvas

        # -----------------------------
        # ROI carpel forward (optional) -> paste-back -> add
        # -----------------------------
        if use_carpel and alpha_carpel != 0.0:
            carpel_crops = []
            carpel_meta = []
            for img_np, rel, (H, W) in zip(imgs_np, rels, hws):
                info = roi_map.get(rel, None)
                if info is None or int(info["carpal_present"]) == 0:
                    carpel_crops.append(torch.zeros(3, 1, 1, dtype=torch.float32))
                    carpel_meta.append((0, (0, 0, 1, 1), (H, W)))
                    continue

                x1, y1, x2, y2 = int(info["carpal_x1"]), int(info["carpal_y1"]), int(info["carpal_x2"]), int(info["carpal_y2"])
                x1 = max(0, min(x1, W - 1))
                y1 = max(0, min(y1, H - 1))
                x2 = max(x1 + 1, min(x2, W))
                y2 = max(y1 + 1, min(y2, H))

                crop_np = img_np[y1:y2, x1:x2, :]
                out = carpel_tf(image=crop_np) if carpel_tf is not None else {"image": crop_np}
                crop_img = out["image"]
                carpel_crops.append(to_chw_tensor(crop_img))
                carpel_meta.append((1, (x1, y1, x2, y2), (H, W)))

            carpel_padded, carpel_sizes = pad_to_max_hw(carpel_crops)
            carpel_padded = carpel_padded.to(device, non_blocking=True)

            with autocast_ctx(enabled=bool(amp)):
                carpel_logits = run_model_get_logits(roi_carpel_model, carpel_padded)

            for i in range(carpel_logits.size(0)):
                present, bbox, orig_hw = carpel_meta[i]
                if present == 0:
                    continue
                ch, cw = carpel_sizes[i]
                crop_logits_i = carpel_logits[i, :, :ch, :cw].float().detach().cpu()

                roi_canvas = paste_roi_logits_to_canvas(
                    roi_logits_crop=crop_logits_i,
                    bbox_xyxy=bbox,
                    orig_hw=orig_hw,
                    output_size=output_size,
                    subset_inds=carpel_subset_inds,
                ).to(device, non_blocking=True)

                base_logits[i] = base_logits[i] + float(alpha_carpel) * roi_canvas

        # -----------------------------
        # logits -> prob -> threshold -> RLE -> append rows
        # -----------------------------
        probs = torch.sigmoid(base_logits)  # (B,C,H,W)
        preds = (probs > float(thr)).detach().cpu().numpy().astype(np.uint8)  # (B,C,H,W)

        for pred, rel in zip(preds, rels):
            image_name = os.path.basename(rel)
            for c, segm in enumerate(pred):
                rles.append(encode_mask_to_rle(segm))
                classes.append(IND2CLASS[c])
                image_names.append(image_name)

    df = pd.DataFrame({"image_name": image_names, "class": classes, "rle": rles})
    return df


# -----------------------------
# Main
# -----------------------------
def main():
    args = parse_args()
    cfg = load_cfg(args.config)

    # Resolve paths from cfg or args overrides
    split_dir = args.split_dir if args.split_dir is not None else cfg.data.split_dir
    image_root = args.image_root if args.image_root is not None else cfg.data.image_root
    fold = int(cfg.data.fold)

    infer_cfg = cfg.infer
    batch_size = int(infer_cfg.batch_size)
    num_workers = int(infer_cfg.num_workers)
    thr = float(infer_cfg.thr)
    input_size = int(infer_cfg.input_size)
    output_size = int(infer_cfg.output_size)

    # Base preprocess
    base_tf = Pre.build_preprocess(name=cfg.preprocess.name, input_size=input_size)

    # ROI preprocess (if roi cfg exists in yaml, prefer it; else reuse base_tf)
    finger_tf = base_tf
    carpel_tf = base_tf
    if hasattr(cfg, "finger_roi_cfg") and hasattr(cfg.finger_roi_cfg, "preprocess"):
        finger_tf = Pre.build_preprocess(name=cfg.finger_roi_cfg.preprocess.name, input_size=input_size)
    if hasattr(cfg, "carpel_roi_cfg") and hasattr(cfg.carpel_roi_cfg, "preprocess"):
        carpel_tf = Pre.build_preprocess(name=cfg.carpel_roi_cfg.preprocess.name, input_size=input_size)

    # Device
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    device = torch.device(args.device)

    # Load val list
    val_files = load_val_list_from_split_dir(split_dir, fold)

    # Dataset/Loader (raw images to avoid double IO)
    ds = XRayValRawDataset(image_root=image_root, filenames=val_files)
    loader = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=raw_collate,
    )

    # Checkpoints
    if args.base_ckpt is not None:
        base_ckpt = args.base_ckpt
    else:
        base_ckpt = os.path.join("checkpoints", f"{cfg.exp.name}.pth")
    if not os.path.isfile(base_ckpt):
        raise FileNotFoundError(f"Base checkpoint not found: {base_ckpt}")

    # Load base model
    print(f"[Load] base_ckpt={base_ckpt}")
    base_model = load_model_from_ckpt(base_ckpt, device).to(device)

    # Optional ROI models
    roi_map = None
    roi_finger_model = None
    roi_carpel_model = None

    if args.use_finger or args.use_carpel:
        # ROI csv default: <split_dir>/../rois/roi_fold{fold}.csv
        if args.roi_csv is not None:
            roi_csv = args.roi_csv
        else:
            roi_csv = os.path.normpath(os.path.join(split_dir, "..", "rois", f"roi_fold{fold}.csv"))
        print(f"[Load] roi_csv={roi_csv}")
        roi_map = load_roi_map(roi_csv)

    if args.use_finger:
        if args.finger_ckpt is not None:
            finger_ckpt = args.finger_ckpt
        else:
            finger_ckpt = os.path.join("checkpoints", f"{cfg.exp.name}_finger.pth")
        if not os.path.isfile(finger_ckpt):
            raise FileNotFoundError(f"Finger ROI checkpoint not found: {finger_ckpt}")
        print(f"[Load] finger_ckpt={finger_ckpt}")
        roi_finger_model = load_model_from_ckpt(finger_ckpt, device).to(device)

    if args.use_carpel:
        if args.carpel_ckpt is not None:
            carpel_ckpt = args.carpel_ckpt
        else:
            carpel_ckpt = os.path.join("checkpoints", f"{cfg.exp.name}_carpel.pth")
        if not os.path.isfile(carpel_ckpt):
            raise FileNotFoundError(f"Carpel ROI checkpoint not found: {carpel_ckpt}")
        print(f"[Load] carpel_ckpt={carpel_ckpt}")
        roi_carpel_model = load_model_from_ckpt(carpel_ckpt, device).to(device)

    # Run inference -> CSV
    df = infer_val_direct_to_csv(
        base_model=base_model,
        roi_finger_model=roi_finger_model,
        roi_carpel_model=roi_carpel_model,
        loader=loader,
        base_tf=base_tf,
        finger_tf=finger_tf,
        carpel_tf=carpel_tf,
        roi_map=roi_map,
        output_size=output_size,
        thr=thr,
        use_finger=bool(args.use_finger),
        use_carpel=bool(args.use_carpel),
        alpha_finger=float(args.alpha_finger),
        alpha_carpel=float(args.alpha_carpel),
        amp=bool(args.amp),
        device=device,
    )

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[DONE] {args.out_csv} 생성완료")


if __name__ == "__main__":
    main()
