import argparse
import albumentations as A

def build_transforms(aug: str):
    if aug == "base":
        return A.Compose([A.Resize(512, 512)])
    if aug == "light":
        return A.Compose([
            A.Resize(512, 512),
            A.HorizontalFlip(p=0.5),
        ])
    if aug == "strong":
        return A.Compose([
            A.Resize(512, 512),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.ShiftScaleRotate(p=0.5),
        ])
    raise ValueError(f"Unknown aug preset: {aug}")

