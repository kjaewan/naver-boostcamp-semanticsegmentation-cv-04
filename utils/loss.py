import torch
import torch.nn as nn
import torch.nn.functional as F

def build_criterion(
    loss_name: str,
    pos_weight: float | None = None,
    focal_alpha: float | None = 0.25,   # None이면 alpha weighting 안 씀
    focal_gamma: float = 2.0,
    mix_weight: float = 0.5,            # *_dice 계열에서 첫 번째 loss 가중치

    #boundary loss 관련
    boundary_kernel: int = 3,           # 3 or 5 추천 (경계 두께/강도 조절)
    boundary_main_weight: float = 0.8,  # (main loss) vs (boundary) mixing weight
    boundary_loss_type: str = "bce",    # "bce" or "dice"

    #tversky loss 관련
    tversky_alpha: float = 0.5,   # FP weight
    tversky_beta: float = 0.5,    # FN weight
    tversky_gamma: float = 1.0,   # focal tversky용
):
    """
    loss_name:
      "bce" | "bce_pos" | "dice" | "bce_dice" | "focal" | "focal_dice"
      "boundary" | "bce_dice_boundary" | "focal_dice_boundary"
      "tversky" | "focalTversky"
      "bce_tversky" | "focal_Tversky" | "bce_focalTversky" | "focal_focalTversky"
      "bce_tversky_boundary" | "focal_tversky_boundary" | "bce_focalTversky_boundary" | "focal_focalTversky_boundary"
    """

    #편의상 focalbce는 그냥 focal로 표기함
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
    
    if loss_name == "boundary":
        return BoundaryLoss(kernel_size=boundary_kernel, loss_type=boundary_loss_type)

    if loss_name == "bce_dice_boundary":
        main = MixLoss(nn.BCEWithLogitsLoss(), DiceLoss(), first_weight=mix_weight)
        boundary = BoundaryLoss(kernel_size=boundary_kernel, loss_type=boundary_loss_type)
        return MixLoss(main, boundary, first_weight=boundary_main_weight)

    if loss_name == "focal_dice_boundary":
        main = MixLoss(
            BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma),
            DiceLoss(),
            first_weight=mix_weight,
        )
        boundary = BoundaryLoss(kernel_size=boundary_kernel, loss_type=boundary_loss_type)
        return MixLoss(main, boundary, first_weight=boundary_main_weight)



    if loss_name == "tversky":
        return TverskyLoss(alpha=tversky_alpha, beta=tversky_beta)

    if loss_name == "focaltversky":
        return FocalTverskyLoss(alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma)



    if loss_name == "bce_tversky":
        main = MixLoss(nn.BCEWithLogitsLoss(), TverskyLoss(alpha=tversky_alpha, beta=tversky_beta), first_weight=mix_weight)
        return main

    if loss_name == "focal_tversky":
        main = MixLoss(
            BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma),
            TverskyLoss(alpha=tversky_alpha, beta=tversky_beta),
            first_weight=mix_weight,
        )
        return main

    if loss_name == "bce_focaltversky":
        main = MixLoss(
            nn.BCEWithLogitsLoss(),
            FocalTverskyLoss(alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma),
            first_weight=mix_weight,
        )
        return main

    if loss_name == "focal_focaltversky":
        main = MixLoss(
            BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma),
            FocalTverskyLoss(alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma),
            first_weight=mix_weight,
        )
        return main





    if loss_name == "bce_tversky_boundary":
        main = MixLoss(nn.BCEWithLogitsLoss(), TverskyLoss(alpha=tversky_alpha, beta=tversky_beta), first_weight=mix_weight)
        boundary = BoundaryLoss(kernel_size=boundary_kernel, loss_type=boundary_loss_type)
        return MixLoss(main, boundary, first_weight=boundary_main_weight)
    
    if loss_name == "focal_tversky_boundary":
        main = MixLoss(BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma), TverskyLoss(alpha=tversky_alpha, beta=tversky_beta), first_weight=mix_weight)
        boundary = BoundaryLoss(kernel_size=boundary_kernel, loss_type=boundary_loss_type)
        return MixLoss(main, boundary, first_weight=boundary_main_weight)

    if loss_name == "bce_focaltversky_boundary":
        main = MixLoss(
            nn.BCEWithLogitsLoss(),
            FocalTverskyLoss(alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma),
            first_weight=mix_weight,
        )
        boundary = BoundaryLoss(kernel_size=boundary_kernel, loss_type=boundary_loss_type)
        return MixLoss(main, boundary, first_weight=boundary_main_weight)


    if loss_name == "focal_focaltversky_boundary":
        main = MixLoss(
            BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma),
            FocalTverskyLoss(alpha=tversky_alpha, beta=tversky_beta, gamma=tversky_gamma),
            first_weight=mix_weight,
        )
        boundary = BoundaryLoss(kernel_size=boundary_kernel, loss_type=boundary_loss_type)
        return MixLoss(main, boundary, first_weight=boundary_main_weight)

    raise ValueError(f"Unknown loss preset: {loss_name}")


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W), targets: (B, C, H, W) in {0,1}
        probs = torch.sigmoid(logits)

        #메모리 레이아웃 최적화
        probs = probs.contiguous()
        targets = targets.contiguous()

        #(B,C,H,W) -> (B,H,W)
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

#팽창과 수축을 이용하여 둘이 빼서 윤곽선만 남김
class BoundaryLoss(nn.Module):
    """
    Boundary loss for multi-label segmentation.
    - Build boundary maps from masks via (dilation - erosion).
    - Compare predicted boundary vs target boundary.
    """
    def __init__(self, kernel_size: int = 3, loss_type: str = "bce", eps: float = 1e-7):
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 3:
            raise ValueError("kernel_size must be odd and >= 3 (e.g., 3 or 5)")
        self.k = int(kernel_size)
        self.p = self.k // 2
        self.eps = eps
        loss_type = str(loss_type).lower()
        if loss_type not in ("bce", "dice"):
            raise ValueError("loss_type must be one of: 'bce', 'dice'")
        self.loss_type = loss_type

    #주변 하나라도 1있으면 1로 만들어서 뚱뚱하게 만듬
    def _dilate(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,C,H,W) in [0,1]
        return F.max_pool2d(x, kernel_size=self.k, stride=1, padding=self.p)

    #주변에 하나라도 0있으면 0으로 만들어서 홀쭉하게만듬
    def _erode(self, x: torch.Tensor) -> torch.Tensor:
        # Erosion via duality: erode(x) = 1 - dilate(1 - x)
        return 1.0 - F.max_pool2d(1.0 - x, kernel_size=self.k, stride=1, padding=self.p)

    def _boundary_map(self, x: torch.Tensor) -> torch.Tensor:
        # boundary = dilate - erode
        b = self._dilate(x) - self._erode(x)
        return b.clamp(0.0, 1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B,C,H,W), targets: (B,C,H,W) in {0,1}
        targets = targets.type_as(logits)

        probs = torch.sigmoid(logits)

        # Boundary maps (soft for probs, binary-ish for targets)
        pred_b = self._boundary_map(probs)
        targ_b = self._boundary_map(targets)

        if self.loss_type == "bce":
            # BCE on boundary probabilities
            return F.binary_cross_entropy(pred_b, targ_b)

        # Dice on boundary maps (type이 DICE인 경우)
        if self.loss_type == "dice":
            dims = (0, 2, 3)
            intersection = (pred_b * targ_b).sum(dims)
            union = pred_b.sum(dims) + targ_b.sum(dims)
            dice = (2.0 * intersection + self.eps) / (union + self.eps)
            return 1.0 - dice.mean()

class TverskyLoss(nn.Module):
    """
    Tversky loss:
      TI = (TP + eps) / (TP + alpha*FP + beta*FN + eps)
      loss = 1 - TI
    """
    def __init__(self, alpha: float = 0.5, beta: float = 0.5, eps: float = 1e-7):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.type_as(logits).contiguous()
        probs = probs.contiguous()

        # Sum over batch + spatial dims, keep channel
        dims = (0, 2, 3)
        tp = (probs * targets).sum(dims)
        fp = (probs * (1.0 - targets)).sum(dims)
        fn = ((1.0 - probs) * targets).sum(dims)

        ti = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1.0 - ti.mean()


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky loss:
      loss = (1 - TI) ** gamma
    """
    def __init__(self, alpha: float = 0.5, beta: float = 0.5, gamma: float = 1.0, eps: float = 1e-7):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.type_as(logits).contiguous()
        probs = probs.contiguous()

        dims = (0, 2, 3)
        tp = (probs * targets).sum(dims)
        fp = (probs * (1.0 - targets)).sum(dims)
        fn = ((1.0 - probs) * targets).sum(dims)

        ti = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        loss = (1.0 - ti).clamp_min(0.0).pow(self.gamma)
        return loss.mean()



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
