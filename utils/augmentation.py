import argparse
import albumentations as A
import cv2

def build_transforms(aug: str):
    if aug == "base":
        return A.Compose([])
    if aug == "light":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
        ])
    if aug == "strong":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.ShiftScaleRotate(p=0.5),
        ])
    
    if aug == "xray_light":
        # Safer, often improves generalization without breaking tiny bones.
        return A.Compose([
            A.HorizontalFlip(p=0.5),

            # Simulate exposure/processing differences (more realistic than brute contrast)
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.RandomToneCurve(scale=0.1, p=0.2),

            # Mild sensor/compression noise
            A.GaussNoise(var_limit=(5.0, 20.0), p=0.25),
            # If your albumentations has it, you can try:
            # A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.15),
        ])

    if aug == "xray_1":
        return A.Compose([
            A.HorizontalFlip(p=0.5),

            # Controlled geometry: small shifts/scale/rotate only
            A.ShiftScaleRotate(
                shift_limit=0.05, #대부분의 손이 중앙에 있긴한데..
                scale_limit=0.10,
                rotate_limit=10,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.70,
            ),

            # Intensity variations
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.RandomToneCurve(scale=0.1, p=0.2),

            # Noise
            A.GaussNoise(var_limit=(5.0, 35.0), p=0.25),
        ])
    
    if aug == "xray_2":
    # Stronger but still "controlled" geometry (important!)
        return A.Compose([
            A.HorizontalFlip(p=0.5),

            # Controlled geometry: small shifts/scale/rotate only
            A.ShiftScaleRotate(
                shift_limit=0.05, #대부분의 손이 중앙에 있긴한데..
                scale_limit=0.10,
                rotate_limit=10,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.70,
            ),

            # Intensity variations
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.RandomToneCurve(scale=0.1, p=0.2),

            # Noise
            A.GaussNoise(var_limit=(5.0, 35.0), p=0.25),

            # Very mild distortions (low p!)
            A.GridDistortion(num_steps=5, distort_limit=0.03, p=0.20),
            A.ElasticTransform(alpha=10, sigma=50, alpha_affine=10, p=0.12),
        ])

    if aug == "xray_geom_only":
        # If you want to isolate geometry effects
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.10,
                rotate_limit=10,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.8,
            ),
            A.GridDistortion(num_steps=5, distort_limit=0.03, p=0.2),
        ])
    
    if aug == "xray_3":
        return A.Compose([
            A.HorizontalFlip(p=0.5), # 손의 좌우 반전은 뼈 구조 학습에 무관하므로 효과적
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, p=0.5),
            
            # 탄성 변형은 확률을 너무 높이지 않는 것이 좋습니다.
            A.OneOf([
                A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=1),
                A.GridDistortion(p=1),
            ], p=0.1),
            
            # 명암 대비 강화는 매우 중요합니다.
            A.OneOf([
                A.RandomBrightnessContrast(p=1),
                A.RandomGamma(p=1),
            ], p=0.1)
        ])
    
    raise ValueError(f"Unknown aug preset: {aug}")

    

