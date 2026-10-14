# 포도 병해충 탐지 API 명세서

디바이스(사용자 앱)로 촬영한 포도 이미지에 병해충 탐지 모델을 적용합니다. 분석 이미지, 문제 부위 crop 이미지, 결과 JSON을 공유 스토리지에 저장하고, 그 결과와 저장 경로를 응답으로 돌려줍니다.

| 항목 | 내용 |
|---|---|
| 버전 | 0.1 |
| Base URL | `http://192.168.50.245:8020` |
| 프로토콜 | HTTP, JSON (`Content-Type: application/json`, UTF-8) |
| 인증 | `X-Api-Key` 헤더 (multispectral 보고서 API와 같은 키) |
| 처리 방식 | 동기. 분석이 끝난 뒤 응답합니다. |
| Swagger UI | `http://192.168.50.245:8020/docs` |

---

## 1. 엔드포인트 목록

| Method | Path | 설명 | 인증 |
|---|---|---|---|
| `GET` | `/health` | 서버와 모델 상태 확인 | 불필요 |
| `POST` | `/analyze` | 디바이스 이미지 병해충 분석 | 필요 |

---

## 2. 인증

`POST /analyze` 요청에는 헤더에 API 키를 넣어야 합니다.

```
X-Api-Key: <API 키>
```

키가 없거나 틀리면 `401 Unauthorized`를 반환합니다.

```json
{"detail": "Invalid API key"}
```

---

## 3. `GET /health`

서버가 떠 있는지, 모델이 로드됐는지 확인합니다.

### 응답 `200 OK`

```json
{
  "status": "ok",
  "modelLoaded": true,
  "modelPath": "/mnt/nas3_cts/experiment/runs/yolo26x_detection_resize_260826/weights/best.pt"
}
```

| 필드 | 타입 | 설명 |
|---|---|---|
| `status` | string | 항상 `"ok"` |
| `modelLoaded` | boolean | 탐지 모델 로드 완료 여부 |
| `modelPath` | string | 사용 중인 모델 파일 경로 |

---

## 4. `POST /analyze`

지정한 디바이스의 원본 이미지를 분석하고 결과를 저장합니다. 분석이 끝나면 해당 디바이스의 요약 `result.json`도 갱신합니다.

### 4.1 요청

```
POST /analyze
Content-Type: application/json
X-Api-Key: <API 키>
```

```json
{
  "externalJobId": "ext-abc123",
  "deviceId": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2",
  "imageNames": ["capture_20260622T082459858Z.jpg"],
  "overwrite": false
}
```

| 필드 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|
| `externalJobId` | string | O | – | 호출 측 작업 ID. 서버 로그 추적용이며 응답에는 포함되지 않습니다. |
| `deviceId` | string | O | – | 디바이스(업로더) ID. 원본 이미지 폴더 이름입니다. |
| `imageNames` | string[] | X | `null` | 분석할 이미지 파일명 목록. 생략하거나 `null`이면 디바이스 폴더의 `*.jpg` 전체가 대상입니다. |
| `overwrite` | boolean | X | `false` | `false`면 이미 결과(`result.json`)가 있는 이미지는 건너뜁니다. `true`면 다시 분석해서 덮어씁니다. |

`deviceId`와 `imageNames` 값 규칙:
- 경로 구분자(`/`)나 `..`가 없는 파일/폴더 이름만 받습니다.
- 원본 이미지는 `<IMAGES_ROOT>/<deviceId>/<imageName>` 위치에 있어야 합니다.
- 파일명이 `capture_YYYYMMDDTHHMMSSmmmZ.jpg` 형식이면 촬영 시각(`captured_at`)과 날짜 폴더를 파일명에서 뽑아 씁니다.
- `imageNames`에 같은 이름이 여러 번 들어 있으면 한 번만 처리합니다.

### 4.2 응답: 성공 `200 OK`

```json
{
  "status": "SUCCEEDED",
  "deviceId": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2",
  "analyzedCount": 1,
  "skippedCount": 0,
  "failedImages": [],
  "summaryRelativePath": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/result.json",
  "results": [
    {
      "imageName": "capture_20260622T082459858Z.jpg",
      "resultRelativePath": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/20260622/capture_20260622T082459858Z/result.json",
      "analysisRelativePath": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/20260622/capture_20260622T082459858Z/analysis.jpg",
      "result": { "...": "5장 이미지 결과 객체 참고" }
    }
  ],
  "errorMessage": null
}
```

| 필드 | 타입 | 설명 |
|---|---|---|
| `status` | string | `"SUCCEEDED"` |
| `deviceId` | string | 요청한 디바이스 ID |
| `analyzedCount` | integer | 이번 요청에서 새로 분석한 이미지 수 |
| `skippedCount` | integer | 결과가 이미 있어 건너뛴 이미지 수 (`overwrite=false`일 때) |
| `failedImages` | string[] | 처리하지 못한 이미지 파일명. 파일이 없거나, 이름 형식이 잘못됐거나, 이미지를 읽지 못한 경우입니다. |
| `summaryRelativePath` | string \| null | 디바이스 요약 `result.json`의 상대 경로 |
| `results` | object[] | 이번에 새로 분석한 이미지의 결과. 건너뛴 이미지는 포함되지 않습니다. |
| `results[].imageName` | string | 원본 이미지 파일명 |
| `results[].resultRelativePath` | string | 이미지 결과 `result.json`의 상대 경로 |
| `results[].analysisRelativePath` | string | bbox를 그린 분석 이미지의 상대 경로 |
| `results[].result` | object | 이미지 결과 객체 ([5장](#5-이미지-결과-객체-result)) |
| `errorMessage` | null | 성공 시 항상 `null` |

> 이미지 일부만 실패해도 `status`는 `"SUCCEEDED"`입니다. 실패한 이미지는 `failedImages`에서 확인하세요.

응답의 **상대 경로**는 결과 저장 루트(`RESULT_ROOT`, 현재 `/mnt/nas3_cts/result`) 기준입니다.

### 4.3 응답: 실패 `200 OK`

요청을 처리할 수 없을 때도 HTTP 상태 코드는 `200`이고, `status`가 `"FAILED"`로 옵니다.

```json
{
  "status": "FAILED",
  "deviceId": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2",
  "analyzedCount": 0,
  "skippedCount": 0,
  "failedImages": [],
  "summaryRelativePath": null,
  "results": [],
  "errorMessage": "디바이스 폴더 없음: /mnt/nas3_cts/images/1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2"
}
```

| 원인 | `errorMessage` 예 |
|---|---|
| `deviceId` 형식 오류 (`/`, `..` 포함) | `잘못된 deviceId: ../etc` |
| 디바이스 폴더 없음 | `디바이스 폴더 없음: <경로>` |
| 분석 중 내부 예외 | `<예외 타입>: <메시지>` |

`deviceId` 형식 오류일 때는 응답의 `deviceId`가 `null`입니다.

### 4.4 HTTP 상태 코드

| 코드 | 의미 |
|---|---|
| `200` | 요청 처리 완료. 성공 여부는 body의 `status`로 판단합니다. |
| `401` | API 키 누락 또는 불일치 |
| `422` | 요청 body 형식 오류 (필수 필드 누락, 타입 불일치 등) |

---

## 5. 이미지 결과 객체 (`result`)

이미지 1장의 분석 결과입니다. 디스크의 `result.json`과 내용이 같습니다. 다만 API 응답에서는 `analysis_image`와 `crop_image`가 상대 경로로 바뀌어 있습니다. 디스크 파일에는 절대 경로로 저장됩니다.

### 5.1 예시

```json
{
  "device_id": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2",
  "image_name": "capture_20260622T082459858Z.jpg",
  "source_image": "/mnt/nas3_cts/images/1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/capture_20260622T082459858Z.jpg",
  "captured_at": "2026-06-22T08:24:59.858Z",
  "analysis_image": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/20260622/capture_20260622T082459858Z/analysis.jpg",
  "detected": true,
  "detections": [
    {
      "id": 0,
      "class_id": 1,
      "class_name": "downy mildew",
      "name_ko": "노균병",
      "name_vi": "Bệnh sương mai",
      "confidence": 0.9158,
      "bbox": [1042, 2269, 1335, 2541],
      "crop_image": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/20260622/capture_20260622T082459858Z/crops/00_downy_mildew.jpg"
    },
    {
      "id": 1,
      "class_id": 1,
      "class_name": "downy mildew",
      "name_ko": "노균병",
      "name_vi": "Bệnh sương mai",
      "confidence": 0.8909,
      "bbox": [1260, 2420, 1483, 2598],
      "crop_image": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/20260622/capture_20260622T082459858Z/crops/01_downy_mildew.jpg"
    },
    {
      "id": 2,
      "class_id": 6,
      "class_name": "magnesium deficiency",
      "name_ko": "마그네슘 결핍",
      "name_vi": "Thiếu magiê",
      "confidence": 0.5087,
      "bbox": [959, 1657, 1177, 1869],
      "crop_image": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/20260622/capture_20260622T082459858Z/crops/02_magnesium_deficiency.jpg"
    },
    {
      "id": 3,
      "class_id": 1,
      "class_name": "downy mildew",
      "name_ko": "노균병",
      "name_vi": "Bệnh sương mai",
      "confidence": 0.4007,
      "bbox": [1264, 2646, 1388, 2795],
      "crop_image": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2/20260622/capture_20260622T082459858Z/crops/03_downy_mildew.jpg"
    }
  ],
  "diseases": [
    {
      "class_id": 1,
      "class_name": "downy mildew",
      "name_ko": "노균병",
      "name_vi": "Bệnh sương mai",
      "count": 3,
      "max_confidence": 0.9158,
      "detection_ids": [0, 1, 3],
      "solutions": [
        "감염 잎·신초 제거",
        "감염 잔재 및 낙엽 제거",
        "노균병 방제용 살균제 살포",
        "캐노피 정리 및 통풍 개선",
        "과습 방지를 위한 관수 조절",
        "잎이 젖는 관수 방식 개선",
        "배수 상태 점검",
        "강우 후 추가 발생 여부 확인"
      ],
      "solutions_vi": [
        "Loại bỏ lá và chồi non bị nhiễm bệnh",
        "Dọn sạch tàn dư bệnh và lá rụng",
        "Phun thuốc trừ nấm phòng trừ bệnh sương mai",
        "Tỉa tán lá và cải thiện độ thông thoáng",
        "Điều chỉnh tưới nước để tránh ẩm ướt quá mức",
        "Cải thiện cách tưới để tránh làm ướt lá",
        "Kiểm tra tình trạng thoát nước",
        "Kiểm tra bệnh phát sinh thêm sau mưa"
      ]
    },
    {
      "class_id": 6,
      "class_name": "magnesium deficiency",
      "name_ko": "마그네슘 결핍",
      "name_vi": "Thiếu magiê",
      "count": 1,
      "max_confidence": 0.5087,
      "detection_ids": [2],
      "solutions": [
        "마그네슘 결핍 증상 확인",
        "잎 조직 분석",
        "토양 상태 확인",
        "마그네슘 엽면시비",
        "황산마그네슘 처리",
        "토양 시비 상태 점검",
        "다른 영양소 불균형 여부 확인",
        "처리 후 잎 증상 변화 확인"
      ],
      "solutions_vi": [
        "Kiểm tra triệu chứng thiếu magiê",
        "Phân tích mô lá",
        "Kiểm tra tình trạng đất",
        "Phun phân bón lá bổ sung magiê",
        "Xử lý bằng magie sulfat",
        "Kiểm tra tình trạng bón phân cho đất",
        "Kiểm tra sự mất cân bằng các chất dinh dưỡng khác",
        "Kiểm tra sự thay đổi triệu chứng trên lá sau xử lý"
      ]
    }
  ]
}
```

### 5.2 필드

| 필드 | 타입 | 설명 |
|---|---|---|
| `device_id` | string | 디바이스 ID |
| `image_name` | string | 원본 이미지 파일명 |
| `source_image` | string | 원본 이미지 **절대 경로** (`RESULT_ROOT` 밖이라 변환하지 않음) |
| `captured_at` | string \| null | 촬영 시각 (UTC, ISO 8601). 파일명에서 추출하며, 형식이 맞지 않으면 `null` |
| `analysis_image` | string | bbox와 클래스명을 그린 분석 이미지 경로 |
| `detected` | boolean | 병해충이 하나라도 검출됐는지 |
| `detections` | object[] | 개별 검출 목록. confidence 높은 순으로 정렬됩니다. |
| `diseases` | object[] | 병해충 종류별로 묶은 목록. `max_confidence` 높은 순으로 정렬됩니다. |

**`detections[]`**: 검출 1건

| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | integer | 이미지 안의 검출 번호 (0부터) |
| `class_id` | integer | 클래스 ID ([6장](#6-클래스-목록)) |
| `class_name` | string | 클래스명 (영문) |
| `name_ko` | string | 클래스명 (한글) |
| `name_vi` | string | 클래스명 (베트남어) |
| `confidence` | number | 신뢰도 (0~1, 소수 4자리) |
| `bbox` | integer[4] | `[x1, y1, x2, y2]`. **원본 이미지** 픽셀 좌표 (좌상단, 우하단) |
| `crop_image` | string | 검출 부위를 잘라낸 이미지 경로. bbox 기준 상하좌우로 10% 여백을 둡니다. |

**`diseases[]`**: 병해충 종류별 요약. 같은 병해충이 여러 번 검출돼도 대응방안은 한 번만 들어갑니다.

| 필드 | 타입 | 설명 |
|---|---|---|
| `class_id` | integer | 클래스 ID |
| `class_name` | string | 클래스명 (영문) |
| `name_ko` | string | 클래스명 (한글) |
| `name_vi` | string | 클래스명 (베트남어) |
| `count` | integer | 이 병해충의 검출 개수 |
| `max_confidence` | number | 이 병해충 검출 중 가장 높은 신뢰도 |
| `detection_ids` | integer[] | 해당하는 `detections[].id` 목록 |
| `solutions` | string[] | 대응방안 목록 (한국어) |
| `solutions_vi` | string[] | 대응방안 목록 (베트남어). `solutions`와 같은 순서·같은 개수 |

검출이 없으면 `detected`는 `false`이고 `detections`, `diseases`는 빈 배열입니다.

---

## 6. 클래스 목록

| class_id | class_name | name_ko | name_vi |
|---|---|---|---|
| 0 | etc | 기타·미확인 | Khác · Chưa xác định |
| 1 | downy mildew | 노균병 | Bệnh sương mai |
| 2 | thrips | 총채벌레 | Bọ trĩ |
| 3 | colomerus vitis | 포도나무혹응애 | Nhện lông nhung hại nho |
| 4 | powdery mildew | 흰가루병 | Bệnh phấn trắng |
| 5 | fruit rot | 과실 부패 | Thối quả |
| 6 | magnesium deficiency | 마그네슘 결핍 | Thiếu magiê |

---

## 7. 저장 구조

결과는 `RESULT_ROOT`(현재 `/mnt/nas3_cts/result`) 아래에 저장됩니다.

```
<RESULT_ROOT>/
└── <deviceId>/
    ├── result.json                      # 디바이스 요약 (분석할 때마다 갱신)
    └── <YYYYMMDD>/                      # 촬영 날짜. 파일명에서 추출 못 하면 unknown_date
        └── <이미지 파일명(확장자 제외)>/
            ├── analysis.jpg             # bbox를 그린 분석 이미지
            ├── result.json              # 이미지 결과 (5장)
            └── crops/
                └── <id 2자리>_<class_name>.jpg   # 예: 00_downy_mildew.jpg
```

같은 이미지를 `overwrite=true`로 다시 분석하면 `analysis.jpg`, `result.json`을 덮어쓰고, 기존 `crops/*.jpg`는 지운 뒤 새로 만듭니다.

### 디바이스 요약 `result.json`

해당 디바이스에서 지금까지 분석된 모든 이미지 결과를 모은 파일입니다.

```json
{
  "device_id": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2",
  "uploader_name": "…",
  "device_model": "SM-A125F",
  "updated_at": "2026-09-28T01:47:21Z",
  "image_count": 5,
  "detected_image_count": 3,
  "images": [ { "...": "이미지 결과 객체 (절대 경로)" } ]
}
```

| 필드 | 타입 | 설명 |
|---|---|---|
| `device_id` | string | 디바이스 ID |
| `uploader_name` | string \| null | 디바이스 레지스트리의 업로더 이름 |
| `device_model` | string \| null | 디바이스 레지스트리의 기기 모델 |
| `updated_at` | string | 요약 파일 갱신 시각 (UTC) |
| `image_count` | integer | 분석된 이미지 수 |
| `detected_image_count` | integer | 병해충이 검출된 이미지 수 |
| `images` | object[] | 이미지 결과 객체 목록 (`captured_at` 오름차순, 경로는 절대 경로) |

---

## 8. 호출 예시

```bash
# 특정 이미지 분석
curl -X POST http://192.168.50.245:8020/analyze \
  -H 'Content-Type: application/json' \
  -H 'X-Api-Key: <API 키>' \
  -d '{
        "externalJobId": "ext-abc123",
        "deviceId": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2",
        "imageNames": ["capture_20260622T082459858Z.jpg"]
      }'

# 디바이스의 미분석 이미지 전체 분석
curl -X POST http://192.168.50.245:8020/analyze \
  -H 'Content-Type: application/json' \
  -H 'X-Api-Key: <API 키>' \
  -d '{"externalJobId": "ext-abc124", "deviceId": "1f37c9b9-cf2b-43d2-8f04-eab5f24d85a2"}'
```

---

## 9. 유의사항

- **처리 시간**: 응답은 분석이 끝난 뒤에 옵니다. `imageNames` 없이 요청하거나 `overwrite=true`로 요청하면 이미지 수에 비례해 오래 걸립니다(수천 장이면 수십 분). 새로 업로드된 이미지만 `imageNames`로 지정해서 호출하는 것을 권장하며, 호출 측 HTTP 타임아웃은 넉넉하게 잡아 주세요.
- **동시 요청**: 서버는 GPU 1개로 요청을 하나씩 순서대로 처리합니다. 요청이 동시에 오면 앞 요청이 끝날 때까지 기다립니다.
- **재호출**: `overwrite=false`(기본값)면 이미 분석된 이미지는 건너뛰므로, 같은 요청을 다시 보내도 안전합니다. 건너뛴 이미지는 `results`에 포함되지 않으니, 필요하면 `resultRelativePath` 규칙([7장](#7-저장-구조))에 따라 파일을 직접 읽으세요.
- **대상 파일**: `imageNames`를 생략하면 확장자가 소문자 `.jpg`인 파일만 대상입니다.
- **모델 전처리**: 원본 이미지를 3264×2448로 리사이즈하고 위아래 절반 타일로 나눈 뒤 감마(0.5)를 보정해서 추론합니다. 학습 때와 같은 방식이며, bbox는 원본 좌표로 되돌려서 돌려줍니다.

---

## 10. 서버 운영

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `DETECTION_API_KEY` | 없음 (프로젝트 루트의 `.detection_api_key` 파일을 읽음) | `X-Api-Key` 검증 값. multispectral `REPORT_API_KEY`와 같은 값입니다. 환경변수와 파일이 모두 없으면 서버가 시작되지 않고, 빈 문자열이면 검사하지 않습니다. 키 파일은 git에 올리지 않습니다. |
| `DETECTION_CONFIG_PATH` | `src/config/config_for_result.yaml` | 설정 파일 경로 |

모델 경로, `IMAGES_ROOT`, `RESULT_ROOT`, 추론 파라미터(`CONF`, `IOU`, `IMGSZ`, `DEVICE`, `BATCH_IMAGES`)는 설정 파일에서 읽습니다. 설정을 바꾸면 서버를 다시 띄워야 합니다.

```bash
cd /home/kevin/cts_koica
nohup /home/kevin/anaconda3/envs/cts_koica/bin/uvicorn src.inference.detection_api:api \
  --host 0.0.0.0 --port 8020 > detection_api.log 2>&1 &

# 종료
pkill -f "src.inference.detection_api:api"
```
