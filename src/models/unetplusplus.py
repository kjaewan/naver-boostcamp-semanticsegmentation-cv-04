"""
UnetPlusPlus with various encoders using segmentation_models_pytorch
"""

import torch.nn as nn
import segmentation_models_pytorch as smp


def build_model(
    num_classes: int,
    pretrained: bool = True,
    encoder_name: str = "tu-tf_efficientnetv2_l",
    **kwargs
):
    """
    UnetPlusPlus 모델 생성
    
    Args:
        num_classes: 출력 클래스 수
        pretrained: pretrained encoder 사용 여부
        encoder_name: encoder 이름 (예: tu-tf_efficientnetv2_l, tu-tf_efficientnetv2_m, efficientnet-b7)
    
    Returns:
        model: UnetPlusPlus 모델 (출력: {"out": tensor})
    """
    encoder_weights = "imagenet" if pretrained else None
    
    print(
        f"[UnetPlusPlus build_model] pretrained={pretrained}, "
        f"encoder_name={encoder_name}, encoder_weights={encoder_weights}, "
        f"num_classes={num_classes}"
    )


    base_model = smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )
    
    # train.py와 호환되도록 {"out": tensor} 형태로 출력하는 wrapper
    model = ModelWrapper(base_model)
    
    return model


class ModelWrapper(nn.Module):
    """
    smp 모델을 torchvision 스타일 출력 형식으로 래핑
    model(x) -> {"out": tensor}
    """
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x):
        out = self.model(x)
        return {"out": out}

