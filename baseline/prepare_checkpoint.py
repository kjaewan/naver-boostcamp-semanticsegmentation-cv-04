"""
기존 state_dict 체크포인트를 inference_with_TTA.py에서 사용할 수 있도록 변환
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class ModelWrapper(nn.Module):
    """model(x)["out"] 형식으로 출력하도록 래핑"""
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x):
        out = self.model(x)
        # smp 모델이 tuple 반환 시 (deep supervision)
        if isinstance(out, tuple):
            out = out[0]
        return {"out": out}


def convert_checkpoint(
    src_path: str,
    dst_path: str,
    model_name: str = "UnetPlusPlus",
    encoder_name: str = "tu-tf_efficientnetv2_l",
    num_classes: int = 29,
    use_deep_supervision: bool = True,
):
    """
    state_dict 체크포인트를 전체 모델 객체로 변환 저장
    """
    print(f"Loading state_dict from: {src_path}")
    
    # 모델 생성
    if use_deep_supervision and model_name == "UnetPlusPlus":
        base_model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
            aux_params=dict(
                pooling='avg',
                dropout=0.5,
                classes=num_classes,
            )
        )
    else:
        base_model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=3,
            classes=num_classes,
        )
    
    # state_dict 로드
    state_dict = torch.load(src_path, map_location='cpu')
    base_model.load_state_dict(state_dict)
    print("✅ state_dict loaded successfully")
    
    # 래퍼로 감싸기
    wrapped_model = ModelWrapper(base_model)
    wrapped_model.eval()
    
    # 전체 모델 저장
    torch.save(wrapped_model, dst_path)
    print(f"✅ Wrapped model saved to: {dst_path}")


if __name__ == "__main__":
    # EfficientNetV2-L 모델 변환
    convert_checkpoint(
        src_path="/home/jaewan/naver/segmentation/code/checkpoints/UnetPlusPlus_tu-tf_efficientnetv2_l_best.pt",
        dst_path="/home/jaewan/naver/pro-cv-semanticsegmentation-cv-04-main/baseline/checkpoints/UnetPlusPlus_tu-tf_efficientnetv2_l.pth",
        encoder_name="tu-tf_efficientnetv2_l",
    )
    
    # 필요시 EfficientNetV2-M 모델도 변환
    # convert_checkpoint(
    #     src_path="/home/jaewan/naver/segmentation/code/checkpoints/UnetPlusPlus_tu-tf_efficientnetv2_m_best.pt",
    #     dst_path="/home/jaewan/naver/pro-cv-semanticsegmentation-cv-04-main/baseline/checkpoints/UnetPlusPlus_tu-tf_efficientnetv2_m.pth",
    #     encoder_name="tu-tf_efficientnetv2_m",
    # )

