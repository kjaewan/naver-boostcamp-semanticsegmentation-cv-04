import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import SegformerForSemanticSegmentation
except ImportError:
    raise ImportError("transformers 설치 필요: pip install transformers")


class SegFormerWrapper(nn.Module):
    def __init__(self, model_name, num_classes, pretrained=True):
        super().__init__()
        
        # Pretrained 가중치 로드 혹은 랜덤 초기화
        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_name,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
        else:
            # Config만 가져와서 초기화 (가중치는 랜덤)
            from transformers import SegformerConfig
            config = SegformerConfig.from_pretrained(model_name, num_labels=num_classes)
            self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x):
        # SegFormer는 내부적으로 loss 계산을 위해 labels를 받을 수 있지만,
        # 여기서는 inference 모드처럼 pixel_values만 전달합니다.
        
        # x: [Batch, 3, H, W]
        original_size = x.shape[-2:]
        
        outputs = self.model(pixel_values=x)
        
        # outputs.logits: [Batch, num_classes, H/4, W/4]
        logits = outputs.logits
        
        # 원본 이미지 크기로 Upsampling
        upsampled_logits = F.interpolate(
            logits, 
            size=original_size, 
            mode="bilinear", 
            align_corners=False
        )
        
        return {"out": upsampled_logits}


def build_model(
    num_classes: int = 29,
    pretrained: bool = True,
    model_name: str = "nvidia/mit-b0",
    **kwargs
):
    """
    SegFormer 모델 생성
    
    Args:
        num_classes: 출력 클래스 수
        pretrained: ImageNet Pretrained 가중치 사용 여부
        model_name: HuggingFace 모델 ID 
                    (예: nvidia/mit-b0, nvidia/mit-b1, ..., nvidia/mit-b5)
    
    Returns:
        model: SegFormerWrapper 모델 (출력: {"out": tensor})
    """
    print(f"[SegFormer build_model] model_name={model_name}, num_classes={num_classes}, pretrained={pretrained}")
    
    model = SegFormerWrapper(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained
    )
    
    return model