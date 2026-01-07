# 🦴 Hand Bone Segmentation Project

손 골격 세그멘테이션을 위한 베이스라인 모델 학습 및 추론 파이프라인입니다.

---

## 📂 1. Project Structure

```text
.
├─ baseline/
│  ├─ inference_with_TTA.py 
│  └─ train.py
├─ checkpoints/                 # train.py에서 학습 완료된 model(.pth) 저장
├─ data/        
│  ├─ splits/                   # (X) gitignore / utils.make_split_dataset.py에서 분할한 val/train CSV 저장
│  ├─ test/                     # (X) gitignore
│  ├─ train/                    # (X) gitignore
│  ├─ rois/                     # (X) gitignore / utils.ROI_segmentation.get_ROIbbox_from_GT.py에서 생성한 bbox 정보 저장
│  └─ meta_data.xlsx            # (X) gitignore
├─ experiments/                 # config(yaml) 및 logs
│  ├─ logs/                     # validation set에 대한 DICE 결과 저장 (image x label)
│  ├─ exp.yaml
│  └─ ensemble_exp.yaml
├─ src/
│  ├─ __init__.py
│  └─ models/                   # train.py에서 불러올 모델 정의 (build_model)
├─ utils/
│  └─ROI_segmentation/
│   ├─get_ROIbbox_from_GT.py    # train dataset의 jsons으로부터 bbox생성.
│   ├─roi.py                    # roi관련 기본적인 유틸
│   ├─show_bbox.ipynb           # bbox 시각화 툴
│   └─train_roi_model.py        # ROI bbox을 crop하여 model훈련.
│  ├─ __init__.py
│  ├─ augmentation.py
│  ├─ calc_metric_with_CSV.py   # 제출용 CSV로부터 DICE 계산 (experiments/logs 저장)
│  ├─ EDA.py
│  ├─ loss.py                   # train.py용 loss function
│  ├─ make_split_dataset.py     # train dataset을 fold별로 분할 (data/splits 저장)
│  ├─ optimizer.py              # train.py용 optimizer
│  ├─ preprocessing.py          # 데이터 전처리(train / inference 공통 적용)
│  ├─ scheduler.py              # train.py용 scheduler
│  ├─ test_on_validation.py     # 체크포인트를 불러와 val set에 대한 pred CSV 저장
│  ├─ test_on_validation_for_unetpp.py    # 체크포인트를 불러와 val set에 대한 pred CSV 저장 (Wrap적용)
│  ├─
│  ├─ TTA.py                    # inference_with_TTA.py용 TTA 모듈
│  └─ visualize.ipynb
├─ .gitignore
├─ README.md
└─ requirements.txt

```

---

## 🚀 2. Quick Start

### 1) 라이브러리 설치

```bash
pip install -r requirements.txt

```

### 2) 모델 학습 및 추론

> **주의:** 하나의 실험 내의 모든 절차는 동일한 `.yaml` 파일을 사용해야 합니다.
> **주의:** 반드시 프로젝트 최상위 루트 폴더에서 명령어를 입력해야 합니다.

#### a. 모델 학습 시작

```bash
python -m baseline.train --config experiments/exp.yaml

```

#### b. Inference (Test Set 예측)

학습된 모델을 불러와 추론을 수행하며, 결과는 `output_{모델이름}.csv`로 저장됩니다.

```bash
python -m baseline.inference_with_TTA --config experiments/exp.yaml

```


---
### 3) 앙상블 진행

다음은 학습된 모델을 바탕으로 앙상블을 하는 단계입니다.

#### a. 앙상블 실행
사전에 학습된 체크포인트 파일을 /checkpoints 으로 이동시킨 후 아래 명령어를 실행합니다.

```bash
python -m utils.ensemble_on_test --config experiments/ensemble_exp.yaml

```




### 4) validation set에 대한 metric 확인
---
다음은 학습된 모델을 바탕으로 validation set에 대한 성능 체크를 하는 단계입니다.

#### a. 단일모델 Validation 예측

검증 데이터셋에 대해 성능 측정을 위한 예측을 수행하며, `val_output_{모델이름}_fold{폴드번호}.csv`로 저장됩니다.

```bash
python -m utils.test_on_validation --config experiments/exp.yaml

```

#### b. 앙상블 모델 Validation 예측
```bash
python -m utils.ensemble_on_validation --config experiments/ensemble_exp0.yaml

```

#### c. CSV로 DICE Metric 산출

앞선 단계 **a** 또는 **b** 에서 생성된 CSV를 기반으로 이미지별/라벨별 상세 DICE 점수를 산출합니다.

```bash
python -m utils.calc_metric_with_CSV --config experiments/exp.yaml

```







---

## ⚙️ 3. Config (YAML) Guide

새로운 학습 파이프라인이나 모델을 실험할 때는 다음 파일들을 위주로 수정 및 생성해 주세요.

1. **설정 파일:** `{모델이름}.yaml` (생성 위치: `./experiments`)
2. **모델 정의:** `{모델이름}.py` (생성 위치: `./src/models`)
3. **기타 수정:** 필요 시 `utils/` 내의 `loss.py`, `optimizer.py`, `scheduler.py` 수정

---

## 💡 Contribution Guide

새로운 학습 파이프라인 실험 시 `baseline/` 폴더 내의 `train.py` 및 `inference.py` 코드를 복사하여 사용해야함

Train :  preprocessing + augmentation 적용
Test : preprocessing + TTA 적용

---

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
