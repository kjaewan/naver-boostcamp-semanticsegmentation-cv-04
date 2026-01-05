# python native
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

# visualization
import matplotlib.pyplot as plt

# 추가
import argparse
import importlib
from omegaconf import OmegaConf
import utils.augmentation as Aug
import utils.make_split_dataset as MkSpData
import utils.loss as L
import utils.optimizer as Opt
import utils.scheduler as Sch
import utils.preprocessing as Pre
import wandb

RANDOM_SEED = 21
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED) # if use multi-GPU
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)



def parse_args():
    p = argparse.ArgumentParser()

    # Config
    p.add_argument("--config", type=str, required=True, help="path to yaml config")

    # Generic overrides: key=value key=value ...
    p.add_argument("--opts", nargs="*", default=[], help="Override config, e.g. train.epochs=50 optimizer.lr=3e-4")

    return p.parse_args()

def load_cfg(args):
    # Load yaml
    cfg = OmegaConf.load(args.config)

    # Apply CLI overrides
    if args.opts:
        override_cfg = OmegaConf.from_dotlist(args.opts)
        cfg = OmegaConf.merge(cfg, override_cfg)

    # (Optional) resolve interpolations
    OmegaConf.resolve(cfg)
    return cfg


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



def maybe_init_wandb(cfg, args):
    """
    Initialize wandb from cfg.exp.wandb (optional).
    Returns (run, log_every).
    """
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
    notes = str(getattr(wb, "notes", ""))

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    run = wandb.init(
        project=project,
        entity=entity,
        name=str(cfg.exp.name),
        config=cfg_dict,
        tags=tags,
        notes=notes,
        mode=mode,
    )

    # Helpful metadata
    try:
        run.config.update({"config_path": str(args.config)}, allow_val_change=True)
        if args.opts:
            run.config.update({"cli_overrides": list(args.opts)}, allow_val_change=True)
    except Exception:
        pass

    log_every = int(getattr(wb, "log_every", 25))
    return run, log_every




#Dataset만들기
class XRayDataset(Dataset):
    def __init__(self, filenames, labelnames, image_root, label_root, 
                 is_train=True, transforms=None):
        """
        filenames: list of relative image paths (e.g., 'ID004/image1661....png')
        labelnames: list of relative json paths  (e.g., 'ID004/image1661....json')
        is_train: True -> apply transforms to both image/mask
                  False -> apply transforms only to image (mask stays as generated)
        transforms: albumentations-like callable that returns dict with 'image' and (optionally) 'mask'
        """
        if len(filenames) != len(labelnames):
            raise ValueError(f"filenames and labelnames must have same length: {len(filenames)} vs {len(labelnames)}")

        self.filenames = list(filenames)
        self.labelnames = list(labelnames)
        self.image_root = image_root
        self.label_root = label_root
        self.is_train = is_train
        self.transforms = transforms

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        # 1) Load image
        image_rel = self.filenames[idx]
        image_path = os.path.join(self.image_root, image_rel)

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")

        image = image.astype(np.float32) / 255.0  # [H, W, 3], float32

        # 2) Build multi-channel mask from json polygons
        label_rel = self.labelnames[idx]
        label_path = os.path.join(self.label_root, label_rel)

        h, w = image.shape[:2]
        mask = np.zeros((h, w, len(CLASSES)), dtype=np.uint8)

        with open(label_path, "r") as f:
            data = json.load(f)

        annotations = data.get("annotations", [])
        for ann in annotations:
            cls_name = ann["label"]
            cls_idx = CLASS2IND[cls_name]
            pts = np.array(ann["points"], dtype=np.int32)

            ch = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(ch, [pts], 1)
            mask[..., cls_idx] = ch

        # 3) Apply transforms
        if self.transforms is not None:
            if self.is_train:
                out = self.transforms(image=image, mask=mask)
                image = out["image"]
                mask = out["mask"]
            else:
                out = self.transforms(image=image)
                image = out["image"]
                # keep mask as-is

        # 4) To tensor: CHW
        if isinstance(image, np.ndarray):
            image = image.transpose(2, 0, 1)  # HWC -> CHW
            image = torch.from_numpy(image).float()
        else:
            # If transforms already returned torch tensor, assume CHW
            image = image.float()

        # mask: HWC -> CHW
        if isinstance(mask, np.ndarray):
            mask = mask.transpose(2, 0, 1)
            mask = torch.from_numpy(mask).float()
        else:
            mask = mask.float()

        return image, mask


def dice_coef(y_true, y_pred):
    y_true_f = y_true.flatten(2)
    y_pred_f = y_pred.flatten(2)
    intersection = torch.sum(y_true_f * y_pred_f, -1)
    
    eps = 0.0001
    return (2. * intersection + eps) / (torch.sum(y_true_f, -1) + torch.sum(y_pred_f, -1) + eps)

def load_model(model_name: str, num_classes: int, pretrained: bool, **kwargs):
    # model_name="fcn_resnet50" -> src.models.fcn_resnet50 모듈 import
    module = importlib.import_module(f"src.models.{model_name}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"src/models/{model_name}.py must define build_model(num_classes, pretrained, **kwargs)")
    return module.build_model(num_classes=num_classes, pretrained=pretrained, **kwargs)


def save_model(model, file_name, save_dir, cfg=None, epoch=None, best_dice=None):
    os.makedirs(save_dir, exist_ok=True)
    output_path = os.path.join(save_dir, file_name)

    # DataParallel/DDP 대응
    state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()

    ckpt = {
        "state_dict": state_dict,
        "epoch": epoch,
        "best_dice": best_dice,
        # 선택: 나중에 어떤 모델이었는지 추적용
        "model_name": getattr(getattr(cfg, "model", None), "name", None) if cfg is not None else None,
        "num_classes": 29,  # 너희 클래스 수 고정이면 이렇게 박아도 됨
    }
    
    torch.save(ckpt, output_path)
    print(f"[Saved] {output_path}")


def validation(epoch, model, data_loader, criterion, thr=0.5, wandb_run=None, global_step=None):
    print(f'Start validation #{epoch:2d}')
    model.eval()
    model = model.cuda()

    dices = []
    with torch.inference_mode():
        n_class = len(CLASSES)
        total_loss = 0
        cnt = 0

        for step, (images, masks) in tqdm(enumerate(data_loader), total=len(data_loader)):
            images, masks = images.cuda(), masks.cuda()         
            
            outputs = model(images)['out']
            
            output_h, output_w = outputs.size(-2), outputs.size(-1)
            mask_h, mask_w = masks.size(-2), masks.size(-1)
            
            # gt와 prediction의 크기가 다른 경우 prediction을 gt에 맞춰 interpolation 합니다.
            if output_h != mask_h or output_w != mask_w:
                outputs = F.interpolate(outputs, size=(mask_h, mask_w), mode="bilinear")
            
            loss = criterion(outputs, masks)
            total_loss += float(loss.item())
            cnt += 1
            
            outputs = torch.sigmoid(outputs)
            outputs = (outputs > thr).detach()
            masks = masks.detach()
            
            dice = dice_coef(outputs, masks)
            dices.append(dice.cpu())
                
    dices = torch.cat(dices, 0)
    dices_per_class = torch.mean(dices, 0)
    dice_str = [
        f"{c:<12}: {d.item():.4f}"
        for c, d in zip(CLASSES, dices_per_class)
    ]
    dice_str = "\n".join(dice_str)
    print(dice_str)
    
    avg_dice = torch.mean(dices_per_class).item()
    avg_loss = (total_loss / max(cnt, 1))
    
    if wandb_run is not None:
        step_for_log = int(global_step) if global_step is not None else int(epoch)
        metrics = {
            "val/avg_dice": avg_dice,
            "val/loss": avg_loss,
            "epoch": int(epoch),
        }
        # per-class dice도 같이
        for c, d in zip(CLASSES, dices_per_class):
            metrics[f"val/dice_{c}"] = float(d.item())

        wandb_run.log(metrics, step=step_for_log)

    return avg_dice


def train(model, data_loader, val_loader, criterion, optimizer, scheduler,
          scheduler_name, num_epoch, val_every, saved_dir, 
          exp_name, thr, wandb_run=None, wandb_log_every=25, cfg=None,):
    print(f'Start training..')
    
    n_class = len(CLASSES)
    best_dice = 0.
    model = model.cuda()

    global_step = 0
    
    for epoch in range(num_epoch):
        model.train()
        
        epoch_loss_sum = 0.0
        epoch_cnt = 0

        for step, (images, masks) in enumerate(data_loader):            
            # gpu 연산을 위해 device 할당합니다.
            images, masks = images.cuda(), masks.cuda()
            #model = model.cuda()
            
            outputs = model(images)['out']
            
            # loss를 계산합니다.
            loss = criterion(outputs, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            
            loss_val = float(loss.item())
            epoch_loss_sum += loss_val
            epoch_cnt += 1

            global_step += 1


            # onecycle: step per iteration
            if scheduler is not None and scheduler_name == "onecycle":
                scheduler.step()


            # step 주기에 따라 loss를 출력합니다.
            if (step + 1) % 25 == 0:
                print(
                    f'{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | '
                    f'Epoch [{epoch+1}/{num_epoch}], '
                    f'Step [{step+1}/{len(data_loader)}], '
                     f'Loss: {round(loss_val,4)}'
                )

            if wandb_run is not None and (global_step % int(wandb_log_every) == 0):
                lr = float(optimizer.param_groups[0].get("lr", 0.0))
                wandb_run.log(
                    {
                        "train/loss": loss_val,
                        "train/lr": lr,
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
                {"train/epoch_loss": avg_train_loss, "train/lr": lr, "epoch": int(epoch + 1)},
                step=int(global_step),
            )

        # validation 주기에 따라 loss를 출력하고 best model을 저장합니다.
        if (epoch + 1) % val_every == 0:
            dice = validation(epoch + 1, model, val_loader, criterion, thr, wandb_run, global_step)
            
            # plateau scheduler needs metric
            if scheduler is not None and scheduler_name == "plateau":
                scheduler.step(dice)

            if best_dice < dice:
                print(f"Best performance at epoch: {epoch + 1}, {best_dice:.4f} -> {dice:.4f}")
                print(f"Save model in {saved_dir}")
                best_dice = dice

                ckpt_name = f"{exp_name}.pth"
                save_model(model, "Unet_EfficientNetb0_exp1.pth", "checkpoints", cfg=cfg, epoch=epoch+1, best_dice=best_dice)
                
                if wandb_run is not None:
                    wandb_run.log({"val/best_dice": float(best_dice)}, step=int(global_step))

                    wb_cfg = getattr(cfg.exp, "wandb", None) if cfg is not None else None
                    log_ckpt = bool(getattr(wb_cfg, "log_ckpt", True)) if wb_cfg is not None else True
                    if log_ckpt:
                        ckpt_path = os.path.join(saved_dir, ckpt_name)
                        try:
                            wandb_run.save(ckpt_path)
                        except Exception:
                            pass


def main():
    ARGS = parse_args()
    CFG = load_cfg(ARGS)

    wandb_run, wandb_log_every = maybe_init_wandb(CFG, ARGS)
    #preprocessing
    pre_tf = Pre.build_preprocess(
        name=CFG.preprocess.name,
        input_size=int(CFG.infer.input_size),
    )

    #Augmentation
    aug_tf = Aug.build_transforms(CFG.aug.name)

    tf = A.Compose(pre_tf.transforms + aug_tf.transforms)



    BATCH_SIZE = CFG.train.batch_size
    LR = CFG.optimizer.lr
    NUM_EPOCHS = CFG.train.epochs
    VAL_EVERY = CFG.train.val_every
    EXP_NAME = CFG.exp.name

    SAVED_DIR = "checkpoints"

    if not os.path.exists(SAVED_DIR):                                                           
        os.makedirs(SAVED_DIR)

    IMAGE_ROOT = CFG.data.image_root
    LABEL_ROOT = CFG.data.label_root

    THR = CFG.infer.thr

    
    #CSV파일 불러오기.
    print("\n##############################")
    print("CSV파일을 불러옵니다\n\n")
    print(f"파일 위치: {CFG.data.split_dir}/split_fold{CFG.data.fold}.csv")
    split_csv = os.path.join(CFG.data.split_dir, f"split_fold{CFG.data.fold}.csv")

    split_df = pd.read_csv(split_csv)

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    valid_df = split_df[split_df["split"] == "valid"].reset_index(drop=True)

    train_images = train_df["image_rel"].tolist()
    train_labels = train_df["label_rel"].tolist()

    valid_images = valid_df["image_rel"].tolist()
    valid_labels = valid_df["label_rel"].tolist()

    print("\n불러오기 예시")
    print(f"[Fold {CFG.data.fold}] train={len(train_images)} valid={len(valid_images)}")
    print("[Train] first:", train_images[0], "|", train_labels[0])
    print("[Valid] first:", valid_images[0], "|", valid_labels[0])

    
    print("\n##############################")
    print("Dataset을 만듭니다.\n\n")
    train_dataset = XRayDataset(
        filenames=train_images,
        labelnames=train_labels,
        image_root=IMAGE_ROOT,
        label_root=LABEL_ROOT,
        is_train=True,
        transforms=tf,   # train augmentation
    )

    valid_dataset = XRayDataset(
        filenames=valid_images,
        labelnames=valid_labels,
        image_root=IMAGE_ROOT,
        label_root=LABEL_ROOT,
        is_train=False,
        transforms=pre_tf,   # valid는 img에 대해서만
    )

    # -------------------------
    # Dataset sanity check
    # -------------------------
    print(f"\ntrain_dataset length: {len(train_dataset)}")
    print(f"valid_dataset length: {len(valid_dataset)}")

    N = 10

    print("\n[Train] first few filenames/labelnames:")
    for i in range(min(N, len(train_dataset))):
        print(f"{i:02d} | img: {train_dataset.filenames[i]} | json: {train_dataset.labelnames[i]}")

    print("\n[Valid] first few filenames/labelnames:")
    for i in range(min(N, len(valid_dataset))):
        print(f"{i:02d} | img: {valid_dataset.filenames[i]} | json: {valid_dataset.labelnames[i]}")



    # (추가) 파일 단위 겹침 검사
    train_files = set(train_dataset.filenames)
    valid_files = set(valid_dataset.filenames)
    overlap_files = train_files & valid_files
    print(f"\nOverlap check (image filenames): {len(overlap_files)}")
    if overlap_files:
        print("Overlap examples:", list(overlap_files)[:10])



    # (추가) 그룹(폴더) 단위 겹침 검사: 사람 단위 분리가 진짜 됐는지 확인
    train_groups = {os.path.dirname(f) for f in train_dataset.filenames}
    valid_groups = {os.path.dirname(f) for f in valid_dataset.filenames}
    overlap_groups = train_groups & valid_groups
    print(f"Overlap check (groups/dirname): {len(overlap_groups)}")
    if overlap_groups:
        print("Overlap group examples:", list(overlap_groups)[:10])


    #Dataloader 생성.
    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        drop_last=True,
    )

    # 주의: validation data는 이미지 크기가 크기 때문에 `num_wokers`는 커지면 메모리 에러가 발생할 수 있습니다.
    valid_loader = DataLoader(
        dataset=valid_dataset, 
        batch_size=4,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )


    # Extract additional model config options (for HRNet, etc.)
    model_kwargs = {}
    for key in ['backbone', 'use_ocr', 'dropout']:
        if hasattr(CFG.model, key):
            model_kwargs[key] = getattr(CFG.model, key)
    
    model = load_model(
        model_name=CFG.model.name,
        num_classes=len(CLASSES),
        pretrained=CFG.model.pretrained,
        **model_kwargs,
    )

    if wandb_run is not None:
        wb_cfg = getattr(CFG.exp, "wandb", None)
        if wb_cfg is not None and bool(getattr(wb_cfg, "watch", False)):
            try:
                wandb.watch(model, log="all", log_freq=int(getattr(wb_cfg, "watch_log_freq", 100)))
            except Exception:
                pass
        
    # Loss function을 정의합니다.
    criterion = L.build_criterion(loss_name = CFG.loss.name, 
                                pos_weight = CFG.loss.pos_weight,
                                focal_alpha = CFG.loss.focal_alpha,
                                focal_gamma = CFG.loss.focal_gamma,
                                mix_weight = CFG.loss.mix_weight,
                                boundary_kernel = CFG.loss.boundary_kernel,
                                boundary_main_weight = CFG.loss.boundary_main_weight,
                                boundary_loss_type = CFG.loss.boundary_loss_type,
                                tversky_alpha = CFG.loss.tversky_alpha,
                                tversky_beta = CFG.loss.tversky_beta,
                                tversky_gamma = CFG.loss.tversky_gamma,
                                hd_kernel = CFG.loss.hd_kernel,
                                hd_max_dist = CFG.loss.hd_max_dist,
                                hd_power = CFG.loss.hd_power,
                                hd_threshold = CFG.loss.hd_threshold,
                                hd_main_weight = CFG.loss.hd_main_weight,
                                )

    # Optimizer를 정의합니다.
    optimizer = Opt.build_optimizer(
            opt_name=CFG.optimizer.name,
            params=model.parameters(),
            lr=LR,
            weight_decay=CFG.optimizer.weight_decay,
            momentum=CFG.optimizer.momentum,
        )

    steps_per_epoch = len(train_loader)

    #Scheduler을 정의
    scheduler = Sch.build_scheduler(
        sched_name=CFG.scheduler.name,
        optimizer=optimizer,
        epochs=NUM_EPOCHS,
        steps_per_epoch=steps_per_epoch,
        gamma=CFG.scheduler.gamma,
        step_size=CFG.scheduler.step_size,
        milestones=CFG.scheduler.milestones,
        min_lr=CFG.scheduler.min_lr,
        t_max=CFG.scheduler.t_max,
        t0=CFG.scheduler.t0,
        t_mult=CFG.scheduler.t_mult,
        max_lr=CFG.scheduler.max_lr,
        pct_start=CFG.scheduler.pct_start,
        div_factor=CFG.scheduler.div_factor,
        final_div_factor=CFG.scheduler.final_div_factor,
        patience=CFG.scheduler.patience,
        factor=CFG.scheduler.factor,
        mode=CFG.scheduler.plateau_mode,
    )

    train(model, train_loader, valid_loader, criterion, optimizer, scheduler,
          CFG.scheduler.name, NUM_EPOCHS, VAL_EVERY, SAVED_DIR, EXP_NAME, THR,
          wandb_run=wandb_run,
          wandb_log_every=wandb_log_every,
          cfg=CFG,)

    if wandb_run is not None:
        try:
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()