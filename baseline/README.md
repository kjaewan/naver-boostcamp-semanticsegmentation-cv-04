## 🔧 재완 추가된 파일

| 파일 | 설명 |
|------|------|
| `baseline/prepare_checkpoint.py` | state_dict 체크포인트를 추론용 형식으로 변환 |
| `baseline/run_inference.py` | TTA 추론 실행 스크립트 |
| `experiments/efficientnetv2_l_infer.yaml` | EfficientNetV2-L 추론 설정 파일 |

### 1. 체크포인트 준비

아래 링크에서 `.pth` 파일을 다운로드 받아 `baseline/checkpoints/` 폴더에 넣어주세요.

📥 [UnetPlusPlus_tu-tf_efficientnetv2_l.pth 다운로드](https://drive.google.com/file/d/1Css8iUWO3S6zurhoFFpSOdMroTo2xz5O/view?usp=drive_link)

### 2. 추론 실행

cd baseline
conda activate seg
python run_inference.py --config ../experiments/efficientnetv2_l_infer.yaml
