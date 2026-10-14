# 베트남 포도 병해충 탐지 (CTS KOICA)

베트남 포도 농가에서 디바이스(사용자 앱)로 촬영한 포도 잎·과실 사진에서 병해충을 탐지하고,
병해충별 대응 방안과 함께 결과를 돌려주는 프로젝트. YOLO 탐지 모델을 학습하고, 학습된 모델을
일괄 분석 스크립트와 HTTP API 서버로 제공한다.

## 탐지 클래스

| ID | 클래스 | 한글 |
|---|---|---|
| 0 | etc | 기타·미확인 |
| 1 | downy mildew | 노균병 |
| 2 | thrips | 총채벌레 |
| 3 | colomerus vitis | 포도나무혹응애 |
| 4 | powdery mildew | 흰가루병 |
| 5 | fruit rot | 과실 부패 |
| 6 | magnesium deficiency | 마그네슘 결핍 |

클래스별 현장 대응 방안(한국어·베트남어)은 [`src/config/solution.txt`](src/config/solution.txt)에 있으며, 분석 결과 JSON에 함께 담긴다.

## 디렉터리 구성

```
src/
  config/       학습·추론·API 설정 (yaml), 대응 방안(solution.txt)
  utils/        전처리: 리사이즈, 감마 보정, 2x2/3x3 타일 분할(라벨 좌표 포함)
  training/     데이터셋 구성·분할, 소수 클래스 오프라인 증강, YOLO 학습/검증
  inference/    device_result_export.py (일괄 분석), detection_api.py (API 서버)
  split_dataset.py   분류용 클래스 폴더 8:1:1 분할 (초기 분류 모델용)
docs/detection_api.md   탐지 API 명세서
result/                 검증셋 예측 결과 CSV
test_model_old/         초기 YOLO11 분류 모델 실험 (학습/평가 스크립트, 리포트)
```

## 파이프라인

1. **전처리** (`src/utils/resize_images*.py`): 원본을 3264×2448로 리사이즈한 뒤 위·아래 절반 타일로
   나누고 감마 0.5로 보정한다. 라벨이 있으면 타일 좌표로 함께 변환한다.
2. **학습셋 구성** (`src/training/resize_dataset_builder.py`): 기종(device)별 이미지 중 라벨 `.txt`가
   있는 이미지만 학습에 포함한다. 라벨이 없는 이미지는 검수 전 또는 불량으로 보고 제외한다.
3. **학습** (`src/training/train_from_resize.py`, 설정 `config_for_train_resize.yaml`): YOLO26x 탐지 모델,
   train/val 9:1 분할.
4. **결과 생성**
   - 일괄: `python -m src.inference.device_result_export` (설정 `config_for_result.yaml`)
   - API: `POST /analyze` (명세 [`docs/detection_api.md`](docs/detection_api.md))

   이미지마다 `analysis.jpg`(bbox 표시), `crops/*.jpg`(문제 부위), `result.json`(검출 목록과 대응 방안)을
   저장한다. 추론에도 학습과 같은 전처리를 적용하고, bbox는 원본 좌표로 되돌린다.

## 결과

**현재 탐지 모델** (`yolo26x_detection_resize_260826`, 검증셋 72장·126개 객체)

| 클래스 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 전체 | 0.656 | 0.528 | 0.527 | 0.332 |
| downy mildew | 0.657 | 0.516 | 0.560 | 0.315 |
| thrips | 0.350 | 0.611 | 0.456 | 0.246 |
| colomerus vitis | 1.000 | 0.456 | 0.495 | 0.315 |
| fruit rot | 0.766 | 0.500 | 0.514 | 0.410 |
| magnesium deficiency | 0.508 | 0.556 | 0.613 | 0.375 |

colomerus vitis(4개), fruit rot(2개)는 검증 샘플이 매우 적어 수치의 신뢰도가 낮다. 디바이스 1대의
이미지 6,097장을 일괄 분석했을 때 3,026장에서 병해충이 검출됐다.

**초기 분류 모델** (`test_model_old/`, YOLO11s 분류, 5클래스, test 531장)

정확도 97.6%, macro F1 0.976. 클래스 체계(Downy Mildew, Erineum Mite, Esca Complex, Healthy,
Powdery Mildew)가 현재 탐지 모델과 다르다.

![초기 분류 모델 예측 예시](test_model_old/runs/classify/val/val_batch0_pred.jpg)

## 실행 환경

- Python 3.11 (conda 환경 `cts_koica`), `ultralytics` 8.4, `torch` 2.5 (CUDA 12.1), `opencv-python`,
  `numpy`, `scikit-learn`, `pyyaml`, `fastapi`, `uvicorn`, `pydantic`
- 데이터, 모델 가중치, 결과는 NAS(`/mnt/nas3_cts/...`)에 있으며 저장소에는 포함하지 않는다.
  경로는 `src/config/*.yaml`에서 지정한다.

### API 서버

```bash
cd <프로젝트 루트>
uvicorn src.inference.detection_api:api --host 0.0.0.0 --port 8020
```

`X-Api-Key` 검증 값은 `DETECTION_API_KEY` 환경변수에서 읽고, 환경변수가 없으면 프로젝트 루트의
`.detection_api_key` 파일에서 읽는다. 둘 다 없으면 서버가 시작되지 않는다.
`src/config/config_for_api.yaml`은 키가 들어 있어 git에서 제외했으며,
[`config_for_api.example.yaml`](src/config/config_for_api.example.yaml)을 복사해 사용한다.
