#현재 작성된 TTA :
# multiscale / hflip, vflip
#   multuscale은 입력 사이즈 자체 / 입력 사이즈 기준 scale(0~1)으로 받을 수 있음.
#   모든 TTA는 resize 이후 적용




import torch
import torch.nn.functional as F

def _resize_images(images: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    # images: [B, C, H, W]
    return F.interpolate(images, size=size_hw, mode="bilinear", align_corners=False)

def _resize_logits(logits: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    # logits: [B, K, h, w] K:class개수
    return F.interpolate(logits, size=size_hw, mode="bilinear", align_corners=False)

def _flip(x: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.flip(x, dims=[dim])

def predict_with_tta(model, images: torch.Tensor, tta_cfg=None):
    """
    Args:
        model: segmentation model. model(images) returns dict with key 'out'
        images: torch.Tensor [B, C, H, W] (already preprocessed/resized by dataset)
        tta_cfg: OmegaConf/dict-like config with keys:
            enabled: bool
            hflip: bool
            vflip: bool
            scales: list (e.g. [512] or [448, 512, 640])
            average: "logits" or "prob" (default: logits)
    Returns:
        avg_logits: torch.Tensor [B, K, H, W] averaged over TTA (logits averaged by default)
    """
    #tta_cfg 없으면 그냥 모델 출력 return
    if tta_cfg is None: 
        out = model(images)["out"]
        return out

    #tta.enabled이 false이어도 그냥 모델 출력 return
    enabled = bool(getattr(tta_cfg, "enabled", False) if not isinstance(tta_cfg, dict) else tta_cfg.get("enabled", False))
    if not enabled:
        out = model(images)["out"]
        return out

    # Read options (support both OmegaConf and dict)
    def _get(key, default=None):
        if isinstance(tta_cfg, dict):
            return tta_cfg.get(key, default)
        return getattr(tta_cfg, key, default)

    hflip = bool(_get("hflip", True))
    vflip = bool(_get("vflip", False))
    scales = _get("scales", None)
    average = _get("average", "logits")  # "logits" or "prob" / 현재 inference기준 logits임(prob로 수정X)

    B, C, H, W = images.shape
    base_hw = (H, W)

    # If scales is None/empty -> use base size only
    if not scales:
        scales = [H]  # assume square resize pipeline

    logits_sum = None
    count = 0

    # Build flip list (augmentation + inverse)
    aug_list = [(lambda x: x, lambda y: y)]  # identity


    #아래에 적용할 TTA
    #한쪽이 aug 적용/ 다른 한쪽은 aug되돌리기.
    if hflip:
        # width dim = -1 for images/logits
        aug_list.append((lambda x: _flip(x, -1), lambda y: _flip(y, -1)))

    if vflip:
        # height dim = -2
        aug_list.append((lambda x: _flip(x, -2), lambda y: _flip(y, -2)))

    for s in scales:
        # scale s can be int (target size). We assume square in your pipeline.
        if isinstance(s, (int,)):
            scaled_hw = (int(s), int(s))
        else:
            # if someone puts float ratio, handle it (optional)
            ratio = float(s)
            scaled_hw = (max(1, int(H * ratio)), max(1, int(W * ratio)))

        x_scaled = images if scaled_hw == base_hw else _resize_images(images, scaled_hw)

        for aug, deaug in aug_list:
            x_aug = aug(x_scaled)
            out = model(x_aug)["out"]  # [B, K, hs, ws]

            # inverse flip back to scaled space
            out = deaug(out)

            # resize logits back to base resolution
            if out.shape[-2:] != base_hw:
                out = _resize_logits(out, base_hw)

            if average == "prob":
                out = torch.sigmoid(out)  # for multilabel; if multiclass use softmax outside

            if logits_sum is None:
                logits_sum = out
            else:
                logits_sum = logits_sum + out
            count += 1

    avg = logits_sum / max(count, 1)

    return avg