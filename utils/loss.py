import torch
import torch.nn as nn
import torch.nn.functional as F

def build_criterion(
    loss_name: str,
    pos_weight: float | None = None,
    focal_alpha: float | None = 0.25,   # None이면 alpha weighting 안 씀
    focal_gamma: float = 2.0,
    mix_weight: float = 0.5,            # *_dice 계열에서 첫 번째 loss 가중치
):
    """
    loss_name:
      "bce" | "bce_pos" | "dice" | "bce_dice" | "focal" | "focal_dice"
    """
    loss_name = loss_name.lower()

    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()

    if loss_name == "bce_pos":
        if pos_weight is None:
            raise ValueError("pos_weight must be provided for loss_name='bce_pos'")
        # pos_weight는 텐서여야 함 (단일 스칼라도 OK)
        # 아니면 기존적인 룰로 따로 만들어두는것도 괜찮을 듯 pos_weight_c ≈ (#negative 픽셀 수) / (#positive 픽셀 수)
        pw = torch.tensor([pos_weight], dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pw)

    if loss_name == "dice":
        return DiceLoss()

    if loss_name == "bce_dice":
        bce = nn.BCEWithLogitsLoss()
        dice = DiceLoss()
        return MixLoss(bce, dice, first_weight=mix_weight)

    if loss_name == "focal":
        return BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma)

    if loss_name == "focal_dice":
        focal = BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma)
        dice = DiceLoss()
        return MixLoss(focal, dice, first_weight=mix_weight)

    raise ValueError(f"Unknown loss preset: {loss_name}")


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W), targets: (B, C, H, W) in {0,1}
        probs = torch.sigmoid(logits)
        probs = probs.contiguous()
        targets = targets.contiguous()

        dims = (0, 2, 3)  # sum over batch + spatial
        intersection = (probs * targets).sum(dims)
        union = probs.sum(dims) + targets.sum(dims)

        dice = (2.0 * intersection + self.eps) / (union + self.eps)
        return 1.0 - dice.mean()


class BinaryFocalLossWithLogits(nn.Module):
    """
    Multi-label binary focal loss for segmentation.
    - alpha: (float or None). If set, alpha weights positives and (1-alpha) weights negatives.
    - gamma: focusing parameter.
    """
    def __init__(self, alpha: float | None = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be one of: 'mean', 'sum', 'none'")
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.type_as(logits)

        # BCE per element (no reduction)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        # p_t = p if y=1 else (1-p)
        prob = torch.sigmoid(logits)
        p_t = prob * targets + (1.0 - prob) * (1.0 - targets)

        # focal factor
        focal_factor = (1.0 - p_t).pow(self.gamma)

        loss = focal_factor * bce

        # alpha weighting (optional)
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class MixLoss(nn.Module):
    """
    loss = first_weight * loss1 + (1-first_weight) * loss2
    """
    def __init__(self, loss1: nn.Module, loss2: nn.Module, first_weight: float = 0.5):
        super().__init__()
        self.loss1 = loss1
        self.loss2 = loss2
        self.w1 = float(first_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.w1 * self.loss1(logits, targets) + (1.0 - self.w1) * self.loss2(logits, targets)
