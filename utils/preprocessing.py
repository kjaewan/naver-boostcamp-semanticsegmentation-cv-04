#train / inference 각각 공통으로 적용되는 전처리 작업
#각 테스트별로 꼭 동일한 전처리를 적용

import albumentations as A
import numpy as np
from functools import partial

def _mask_border(img: np.ndarray, border: int = 80, **kwargs) -> np.ndarray:
    # img: (H, W, C)
    out = img.copy()
    b = int(border)
    if b <= 0:
        return out

    out[:b, :, :] = 0          # top
    out[:, :b, :] = 0          # left
    out[:, -b:, :] = 0         # right
    return out


def build_preprocess(name: str, input_size: int, border: int = 80):
    """
    Common preprocessing for train/infer.
    - name: "resize" or "clahe_resize"
    - input_size: target H=W
    """
    name = str(name)

    if name == "base":
        return A.Compose([
        ])

    if name == "resize":
        return A.Compose([
            A.Resize(input_size, input_size),
        ])
    
    if name == "clahe":
        return A.Compose([
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
        ])


    if name == "clahe_resize":
        return A.Compose([
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
            A.Resize(input_size, input_size),
        ])


    if name == "border_mask_resize":
        fn = partial(_mask_border, border=border)
        return A.Compose([
            A.Lambda(image=fn),
            # A.Lambda(image=fn, mask=fn) #일단 굳이 테두리에 라벨이 없으니 이미지에만.
            A.Resize(input_size, input_size),
        ])

    if name == "clahe_border_mask_resize":
        fn = partial(_mask_border, border=border)
        return A.Compose([      
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
            A.Lambda(image=fn),
            A.Resize(input_size, input_size),
        ])
    

    if name == "clahe_border_mask":
        fn = partial(_mask_border, border=border)
        return A.Compose([      
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
            A.Lambda(image=fn),
        ])
    

    raise ValueError(f"Unknown preprocess preset: {name}")
