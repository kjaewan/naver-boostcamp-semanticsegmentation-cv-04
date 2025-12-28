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

def load_model(model_name: str, num_classes: int, pretrained: bool):
    # model_name="fcn_resnet50" -> src.models.fcn_resnet50 모듈 import
    module = importlib.import_module(f"src.models.{model_name}")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"src/models/{model_name}.py must define build_model(num_classes, pretrained, **kwargs)")
    return module.build_model(num_classes=num_classes, pretrained=pretrained)


def save_model(model, file_name, save_dir):
    output_path = os.path.join(save_dir, file_name)
    torch.save(model, output_path)


def validation(epoch, model, data_loader, criterion, thr=0.5):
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
            total_loss += loss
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
    
    return avg_dice


def train(model, data_loader, val_loader, criterion, optimizer, scheduler,
          scheduler_name, num_epoch, val_every, saved_dir, exp_name,):
    print(f'Start training..')
    
    n_class = len(CLASSES)
    best_dice = 0.
    model = model.cuda()
    
    for epoch in range(num_epoch):
        model.train()
        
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

            # onecycle: step per iteration
            if scheduler is not None and scheduler_name == "onecycle":
                scheduler.step()

            
            # step 주기에 따라 loss를 출력합니다.
            if (step + 1) % 25 == 0:
                print(
                    f'{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | '
                    f'Epoch [{epoch+1}/{num_epoch}], '
                    f'Step [{step+1}/{len(data_loader)}], '
                    f'Loss: {round(loss.item(),4)}'
                )
        
        # epoch-based schedulers
        if scheduler is not None and scheduler_name not in ["plateau", "onecycle"]:
            scheduler.step()



        # validation 주기에 따라 loss를 출력하고 best model을 저장합니다.
        if (epoch + 1) % val_every == 0:
            dice = validation(epoch + 1, model, val_loader, criterion)
            
            # plateau scheduler needs metric
            if scheduler is not None and scheduler_name == "plateau":
                scheduler.step(dice)

            if best_dice < dice:
                print(f"Best performance at epoch: {epoch + 1}, {best_dice:.4f} -> {dice:.4f}")
                print(f"Save model in {saved_dir}")
                best_dice = dice
                save_model(model, file_name = f"{exp_name}.pth", save_dir=saved_dir)



def main():
    ARGS = parse_args()
    CFG = load_cfg(ARGS)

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


    model = load_model(
        model_name=CFG.model.name,
        num_classes=len(CLASSES),
        pretrained=CFG.model.pretrained,
    )

    # Loss function을 정의합니다.
    criterion = L.build_criterion(loss_name = CFG.loss.name, 
                                pos_weight = CFG.loss.pos_weight,
                                focal_alpha = CFG.loss.focal_alpha,
                                focal_gamma = CFG.loss.focal_gamma,
                                mix_weight = CFG.loss.mix_weight,)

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
          CFG.scheduler.name, NUM_EPOCHS, VAL_EVERY, SAVED_DIR, EXP_NAME,)



if __name__ == "__main__":
    main()