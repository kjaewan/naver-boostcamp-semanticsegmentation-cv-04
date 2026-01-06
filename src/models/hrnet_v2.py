"""
HRNet-V2 세그멘테이션 모델

timm 백본 기반 HRNet-V2 구현.
train_kfold.py와 동일한 SimpleSegHead 구조 사용.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    raise ImportError("timm 설치 필요: pip install timm")


class SimpleSegHead(nn.Module):
    """
    Simple Segmentation Head
    
    채널을 256으로 줄여서 경량화한 버전.
    train_kfold.py와 동일한 구조.
    """
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_classes, 1)
        )
    
    def forward(self, x):
        return self.head(x)


class HRNetSimple(nn.Module):
    """
    HRNet + Simple Seg Head
    
    train_kfold.py와 동일한 구조.
    kfold 체크포인트와 호환됨.
    """
    
    def __init__(self, backbone_name='hrnet_w48', num_classes=29, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3)
        )
        
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 64, 64)
            dummy_features = self.backbone(dummy_input)
            in_channels_list = [f.shape[1] for f in dummy_features]
        
        total_channels = sum(in_channels_list)
        self.seg_head = SimpleSegHead(total_channels, num_classes)
    
    def forward(self, x):
        input_size = x.shape[2:]
        features = self.backbone(x)
        h, w = features[0].shape[2:]
        
        upsampled = [features[0]]
        for f in features[1:]:
            upsampled.append(F.interpolate(f, size=(h, w), mode='bilinear', align_corners=True))
        
        out = self.seg_head(torch.cat(upsampled, dim=1))
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        
        # dict 형태로 반환 (inference_with_TTA.py 호환)
        return {'out': out}


def build_model(
    num_classes: int = 29,
    pretrained: bool = True,
    backbone: str = "hrnet_w48",
    **kwargs
) -> nn.Module:
    """
    HRNet 모델 생성
    
    Args:
        num_classes: 클래스 수 (손 뼈: 29)
        pretrained: ImageNet pretrained 사용 여부
        backbone: 백본 종류 (hrnet_w18 / w32 / w48)
    """
    print(f"[HRNet build_model] pretrained={pretrained}, backbone={backbone}, num_classes={num_classes}")
    backbone_map = {
        "hrnet_w18": "hrnet_w18",
        "hrnet_w32": "hrnet_w32", 
        "hrnet_w48": "hrnet_w48",
        "hrnet_w18_small": "hrnet_w18_small",
        "hrnet_w18_small_v2": "hrnet_w18_small_v2",
    }
    
    backbone_name = backbone_map.get(backbone, backbone)
    
    return HRNetSimple(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
    )
