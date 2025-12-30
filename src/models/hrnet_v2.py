"""
HRNet-V2 세그멘테이션 모델

timm 백본 기반 HRNet-V2 구현.
고해상도 feature를 끝까지 유지해서 작은 뼈(Pisiform, Trapezoid 등) 세그멘테이션에 적합함.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    raise ImportError("timm 설치 필요: pip install timm")


class HRNetV2Seg(nn.Module):
    """
    HRNet-V2 세그멘테이션 모델
    
    timm HRNet 백본 + segmentation head 구성.
    torchvision 모델처럼 {'out': logits} 형태로 반환.
    """
    
    def __init__(
        self,
        backbone_name: str = "hrnet_w48",
        num_classes: int = 29,
        pretrained: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # timm에서 HRNet 백본 로드
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),  # 4개 스테이지 전부 사용
        )
        
        # 채널 수 확인 (timm feature_info가 부정확한 경우 있어서 직접 체크)
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 64, 64)
            dummy_features = self.backbone(dummy_input)
            in_channels_list = [f.shape[1] for f in dummy_features]
        
        total_channels = sum(in_channels_list)
        self.in_channels_list = in_channels_list
        
        # 세그멘테이션 헤드
        self.seg_head = nn.Sequential(
            nn.Conv2d(total_channels, total_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(total_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(total_channels, num_classes, kernel_size=1),
        )
        
        self._init_weights()
        
    def _init_weights(self):
        """세그멘테이션 헤드 가중치 초기화"""
        for m in self.seg_head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> dict:
        input_size = x.shape[2:]
        
        # 백본에서 멀티스케일 feature 추출
        features = self.backbone(x)
        
        # 가장 해상도 높은 feature에 맞춰서 전부 업샘플링
        target_size = features[0].shape[2:]
        
        upsampled_features = []
        for feat in features:
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=True)
            upsampled_features.append(feat)
        
        # 채널 방향으로 concat
        fused = torch.cat(upsampled_features, dim=1)
        
        # 세그멘테이션 헤드 통과
        out = self.seg_head(fused)
        
        # 입력 크기로 업샘플링
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        
        return {'out': out}


class HRNetV2SegWithOCR(nn.Module):
    """
    HRNet-V2 + OCR (Object Contextual Representations)
    
    OCR은 클래스별 context를 모델링해서 세그멘테이션 성능 올려줌.
    작은 뼈처럼 주변 맥락이 중요한 경우에 효과적.
    """
    
    def __init__(
        self,
        backbone_name: str = "hrnet_w48",
        num_classes: int = 29,
        pretrained: bool = True,
        ocr_mid_channels: int = 512,
        ocr_key_channels: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        
        # 채널 수 체크
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 64, 64)
            dummy_features = self.backbone(dummy_input)
            in_channels_list = [f.shape[1] for f in dummy_features]
        
        total_channels = sum(in_channels_list)
        
        # Aux 헤드: soft object region 예측용
        self.aux_head = nn.Sequential(
            nn.Conv2d(total_channels, total_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(total_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(total_channels, num_classes, kernel_size=1),
        )
        
        # OCR 모듈
        self.conv_context = nn.Sequential(
            nn.Conv2d(total_channels, ocr_mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ocr_mid_channels),
            nn.ReLU(inplace=True),
        )
        
        # 픽셀-오브젝트 관계 학습용 conv들
        self.f_pixel = nn.Sequential(
            nn.Conv2d(ocr_mid_channels, ocr_key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(ocr_key_channels),
            nn.ReLU(inplace=True),
        )
        
        self.f_object = nn.Sequential(
            nn.Conv2d(ocr_mid_channels, ocr_key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(ocr_key_channels),
            nn.ReLU(inplace=True),
        )
        
        self.f_down = nn.Sequential(
            nn.Conv2d(ocr_mid_channels, ocr_key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(ocr_key_channels),
            nn.ReLU(inplace=True),
        )
        
        self.f_up = nn.Sequential(
            nn.Conv2d(ocr_key_channels, ocr_mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(ocr_mid_channels),
            nn.ReLU(inplace=True),
        )
        
        # 최종 분류 헤드
        self.cls_head = nn.Sequential(
            nn.Conv2d(ocr_mid_channels * 2, ocr_mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(ocr_mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(ocr_mid_channels, num_classes, kernel_size=1),
        )
        
        self.num_classes = num_classes
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _object_context(self, context: torch.Tensor, soft_regions: torch.Tensor) -> torch.Tensor:
        """OCR: 클래스별 context 계산"""
        B, C, H, W = context.shape
        K = self.num_classes
        
        context_flat = context.view(B, C, -1)
        soft_regions_flat = soft_regions.view(B, K, -1)
        
        # 클래스별로 soft attention 정규화
        soft_regions_norm = F.softmax(soft_regions_flat, dim=2)
        
        # 클래스별 feature representation
        object_repr = torch.bmm(soft_regions_norm, context_flat.transpose(1, 2))
        
        # 픽셀-오브젝트 attention
        pixel_feat = self.f_pixel(context).view(B, -1, H * W)
        object_feat = self.f_object(context)
        object_feat = torch.bmm(soft_regions_norm, object_feat.view(B, -1, H * W).transpose(1, 2))
        
        attn = torch.bmm(object_feat, pixel_feat)
        attn = F.softmax(attn, dim=1)
        
        # attention 기반으로 context 집계
        context_down = self.f_down(context).view(B, -1, H * W)
        object_context = torch.bmm(soft_regions_norm, context_down.transpose(1, 2))
        
        ocr_feat = torch.bmm(object_context.transpose(1, 2), attn)
        ocr_feat = ocr_feat.view(B, -1, H, W)
        ocr_feat = self.f_up(ocr_feat)
        
        return ocr_feat
    
    def forward(self, x: torch.Tensor) -> dict:
        input_size = x.shape[2:]
        
        features = self.backbone(x)
        target_size = features[0].shape[2:]
        
        upsampled_features = []
        for feat in features:
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=True)
            upsampled_features.append(feat)
        
        fused = torch.cat(upsampled_features, dim=1)
        
        # Aux 예측 (soft region)
        aux_out = self.aux_head(fused)
        soft_regions = F.interpolate(aux_out, size=target_size, mode='bilinear', align_corners=True)
        
        # Context + OCR
        context = self.conv_context(fused)
        ocr_feat = self._object_context(context, soft_regions)
        
        # concat해서 최종 예측
        combined = torch.cat([context, ocr_feat], dim=1)
        out = self.cls_head(combined)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        
        return {'out': out, 'aux': F.interpolate(aux_out, size=input_size, mode='bilinear', align_corners=True)}


def build_model(
    num_classes: int = 29,
    pretrained: bool = True,
    backbone: str = "hrnet_w48",
    use_ocr: bool = False,
    dropout: float = 0.1,
    **kwargs
) -> nn.Module:
    """
    HRNet-V2 모델 생성
    
    Args:
        num_classes: 클래스 수 (손 뼈: 29)
        pretrained: ImageNet pretrained 사용 여부
        backbone: 백본 종류 (hrnet_w18 / w32 / w48)
        use_ocr: OCR 모듈 사용할지
        dropout: dropout 비율
    """
    backbone_map = {
        "hrnet_w18": "hrnet_w18",
        "hrnet_w32": "hrnet_w32", 
        "hrnet_w48": "hrnet_w48",
        "hrnet_w18_small": "hrnet_w18_small",
        "hrnet_w18_small_v2": "hrnet_w18_small_v2",
    }
    
    backbone_name = backbone_map.get(backbone, backbone)
    
    if use_ocr:
        model = HRNetV2SegWithOCR(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    else:
        model = HRNetV2Seg(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    
    return model
