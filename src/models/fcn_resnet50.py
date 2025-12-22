import torch.nn as nn
from torchvision import models

def build_model(num_classes: int, pretrained: bool = True, **kwargs):
    # torchvision 버전에 따라 pretrained/weights 차이 대응
    try:
        model = models.segmentation.fcn_resnet50(pretrained=pretrained, **kwargs)
    except TypeError:
        weights = "DEFAULT" if pretrained else None
        model = models.segmentation.fcn_resnet50(weights=weights, **kwargs)

    # 마지막 classifier conv를 num_classes로 교체 (인덱스 고정 대신 -1 권장)
    last = model.classifier[-1]
    model.classifier[-1] = nn.Conv2d(
        in_channels=last.in_channels,
        out_channels=num_classes,
        kernel_size=last.kernel_size,
        stride=last.stride,
        padding=last.padding,
        dilation=last.dilation,
        groups=last.groups,
        bias=(last.bias is not None),
        padding_mode=last.padding_mode,
    )

    return model
