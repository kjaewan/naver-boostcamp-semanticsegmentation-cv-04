import torch.nn as nn
from torchvision import models
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights


def _replace_last_conv(conv: nn.Conv2d, out_channels: int) -> nn.Conv2d:
    # Preserve all conv hyperparams; only change out_channels.
    return nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=conv.padding_mode,
    )


def build_model(num_classes: int, pretrained: bool = True, **kwargs):
    """
    DeepLabV3+ (torchvision implementation: DeepLabV3 with ResNet backbone)
    - torchvision exposes it as `deeplabv3_resnet50/101`.
    - This follows the same "build_model" signature/style as your FCN file.

    Notes:
      * The returned model outputs a dict: {"out": logits, "aux": ... (optional)}
      * If you want aux loss, pass aux_loss=True through kwargs.
    """
    weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None
    model = models.segmentation.deeplabv3_resnet50(weights=weights, **kwargs)

    # Replace classifier last conv to match num_classes
    # classifier: DeepLabHead(...), last layer is usually Conv2d at [-1]
    last = model.classifier[-1]
    if not isinstance(last, nn.Conv2d):
        raise TypeError(
            f"Expected model.classifier[-1] to be nn.Conv2d, got: {type(last)}"
        )
    model.classifier[-1] = _replace_last_conv(last, num_classes)

    # If aux_classifier exists (when aux_loss=True), replace it too
    if hasattr(model, "aux_classifier") and model.aux_classifier is not None:
        aux_last = model.aux_classifier[-1]
        if not isinstance(aux_last, nn.Conv2d):
            raise TypeError(
                f"Expected model.aux_classifier[-1] to be nn.Conv2d, got: {type(aux_last)}"
            )
        model.aux_classifier[-1] = _replace_last_conv(aux_last, num_classes)

    return model
