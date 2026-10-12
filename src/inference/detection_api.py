"""병해충 탐지 결과 생성 API 서버.

디바이스(사용자 촬영) 원본 이미지에 best.pt 탐지 모델을 적용해
RESULT_ROOT 아래에 analysis.jpg / crops / result.json 을 저장하고,
RESULT_ROOT 기준 상대 경로와 결과를 응답한다.
(추론·저장 로직은 device_result_export.py 와 공유)

엔드포인트:
    POST /analyze   →  200 OK + {"status": "SUCCEEDED"|"FAILED", ...}
    GET  /health    →  200 OK

요청 body:
    {
      "externalJobId": "ext-abc123",
      "deviceId":      "f2fa91ac-02d7-43c0-9e3c-dde7cbc7960f",
      "imageNames":    ["capture_20260622T082434712Z.jpg"],   # 선택, 생략 시 미분석 이미지 전체
      "overwrite":     false                                   # 선택, true면 기존 result.json 도 재분석
    }

응답:
    성공: {
      "status": "SUCCEEDED",
      "deviceId": "...",
      "analyzedCount": 1,
      "skippedCount": 0,                 # 이미 result.json 이 있어 건너뛴 수
      "failedImages": [],                # 파일 없음 / 로드 실패
      "summaryRelativePath": "<deviceId>/result.json",
      "results": [
        {
          "imageName": "capture_20260622T082434712Z.jpg",
          "resultRelativePath":   "<deviceId>/20260622/capture_.../result.json",
          "analysisRelativePath": "<deviceId>/20260622/capture_.../analysis.jpg",
          "result": { ...result.json 내용 (경로는 상대 경로로 변환)... }
        }
      ]
    }
    실패: {"status": "FAILED", "errorMessage": "..."}

환경변수:
    DETECTION_API_KEY     : 호출자의 X-Api-Key 헤더 검증 (multispectral REPORT_API_KEY 와 동일한 값,
                            없으면 프로젝트 루트의 .detection_api_key 파일을 읽음, 빈 문자열이면 검사 생략)
    DETECTION_CONFIG_PATH : 설정 파일 경로 (기본 src/config/config_for_result.yaml)

실행 (프로젝트 루트에서):
    uvicorn src.inference.detection_api:api --host 0.0.0.0 --port 8020
"""

import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.device_result_export import (
    analyze_batch,
    image_out_dir,
    load_device_registry,
    load_resources,
    write_device_summary,
)
from src.utils.config_loader import load_config


# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────
API_KEY_FILE = PROJECT_ROOT / ".detection_api_key"   # git 제외. 환경변수가 없을 때 사용
EXPECTED_API_KEY = os.getenv("DETECTION_API_KEY")
if EXPECTED_API_KEY is None and API_KEY_FILE.exists():
    EXPECTED_API_KEY = API_KEY_FILE.read_text().strip()
if EXPECTED_API_KEY is None:
    raise RuntimeError(
        f"API 키가 없습니다. DETECTION_API_KEY 환경변수나 {API_KEY_FILE} 파일을 설정하세요 "
        '(검사를 생략하려면 DETECTION_API_KEY="").'
    )
CONFIG_PATH = os.getenv(
    "DETECTION_CONFIG_PATH",
    str(PROJECT_ROOT / "src" / "config" / "config_for_result.yaml"),
)

config = load_config(CONFIG_PATH)
IMAGES_ROOT = Path(config["IMAGES_ROOT"])
RESULT_ROOT = Path(config["RESULT_ROOT"])
BATCH_IMAGES = int(config.get("BATCH_IMAGES", 8))
LOAD_WORKERS = int(config.get("LOAD_WORKERS", 4))


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# 서버 기동 시 1회 로드 (lifespan)
_resources = {}
# 같은 모델로 동시에 predict 하지 않도록, 또 같은 디바이스 요약을 동시에 쓰지 않도록 직렬화
_analyze_lock = threading.Lock()


# ──────────────────────────────────────────────
# Pydantic 모델
# ──────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    externalJobId: str
    deviceId:      str
    imageNames:    Optional[List[str]] = None
    overwrite:     bool = False


class ImageResult(BaseModel):
    imageName:            str
    resultRelativePath:   str
    analysisRelativePath: str
    result:               dict


class AnalyzeResponse(BaseModel):
    status: str                                      # "SUCCEEDED" or "FAILED"
    deviceId:            Optional[str] = None
    analyzedCount:       int = 0
    skippedCount:        int = 0
    failedImages:        List[str] = []
    summaryRelativePath: Optional[str] = None
    results:             List[ImageResult] = []
    errorMessage:        Optional[str] = None


# ──────────────────────────────────────────────
# FastAPI 앱
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"모델 로드: {config['DETECTION_MODEL_PATH']}")
    model, names, solutions = load_resources(config)
    _resources.update(model=model, names=names, solutions=solutions)
    logger.info(f"모델 로드 완료: classes={names}")
    yield
    _resources.clear()


api = FastAPI(title="Grape Disease Detection API", version="0.1", lifespan=lifespan)


@api.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "modelLoaded": "model" in _resources,
        "modelPath": config["DETECTION_MODEL_PATH"],
    }


def _verify_api_key(x_api_key: Optional[str]) -> None:
    """X-Api-Key 검증. 비어 있으면 검사 생략 (개발 편의)."""
    if not EXPECTED_API_KEY:
        return
    if x_api_key != EXPECTED_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def _is_plain_name(name: str) -> bool:
    """경로 구분자·상위 경로가 없는 단일 파일/폴더 이름인지."""
    return bool(name) and name not in (".", "..") and Path(name).name == name


def _to_relative(path) -> str:
    """RESULT_ROOT 기준 상대 경로로 변환. 루트 밖이면 절대 경로 그대로."""
    try:
        return str(Path(path).resolve().relative_to(RESULT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _relativize_result(result: dict) -> dict:
    """result.json 내용 중 RESULT_ROOT 아래 경로를 상대 경로로 바꾼 사본."""
    out = dict(result)
    out["analysis_image"] = _to_relative(result["analysis_image"])
    out["detections"] = [
        {**d, "crop_image": _to_relative(d["crop_image"])} for d in result["detections"]
    ]
    return out


@api.post("/analyze", response_model=AnalyzeResponse)
def analyze(
    req: AnalyzeRequest,
    x_api_key: Optional[str] = Header(None, alias="X-Api-Key"),
) -> AnalyzeResponse:
    """디바이스 이미지 병해충 분석 (동기 응답)."""
    _verify_api_key(x_api_key)

    log_prefix = f"[{req.externalJobId}] "
    logger.info(
        f"{log_prefix}분석 요청: deviceId={req.deviceId} "
        f"images={len(req.imageNames) if req.imageNames is not None else 'ALL'} overwrite={req.overwrite}"
    )

    if not _is_plain_name(req.deviceId):
        return AnalyzeResponse(status="FAILED", errorMessage=f"잘못된 deviceId: {req.deviceId}")
    device_dir = IMAGES_ROOT / req.deviceId
    if not device_dir.is_dir():
        msg = f"디바이스 폴더 없음: {device_dir}"
        logger.warning(f"{log_prefix}{msg}")
        return AnalyzeResponse(status="FAILED", deviceId=req.deviceId, errorMessage=msg)

    # 분석 대상 이미지 결정
    failed_images = []
    if req.imageNames is None:
        candidates = sorted(p for p in device_dir.glob("*.jpg") if p.is_file())
    else:
        candidates = []
        for name in dict.fromkeys(req.imageNames):   # 순서 유지 중복 제거
            p = device_dir / name
            if _is_plain_name(name) and p.is_file():
                candidates.append(p)
            else:
                failed_images.append(name)
    todo = [p for p in candidates
            if req.overwrite or not (image_out_dir(RESULT_ROOT, req.deviceId, p) / "result.json").exists()]
    skipped = len(candidates) - len(todo)

    try:
        with _analyze_lock:
            results = []
            with ThreadPoolExecutor(max_workers=LOAD_WORKERS) as pool:
                for start in range(0, len(todo), BATCH_IMAGES):
                    saved, failed = analyze_batch(
                        _resources["model"], todo[start:start + BATCH_IMAGES], req.deviceId,
                        RESULT_ROOT, _resources["names"], _resources["solutions"], config, pool,
                    )
                    results.extend(saved)
                    failed_images.extend(p.name for p in failed)

            summary_rel = None
            if (RESULT_ROOT / req.deviceId).exists():
                registry = load_device_registry(
                    config.get("DEVICE_REGISTRY", IMAGES_ROOT / "_device-registry.json")
                )
                write_device_summary(RESULT_ROOT, req.deviceId, registry)
                summary_rel = _to_relative(RESULT_ROOT / req.deviceId / "result.json")
    except Exception as e:
        logger.exception(f"{log_prefix}분석 예외")
        return AnalyzeResponse(
            status="FAILED",
            deviceId=req.deviceId,
            errorMessage=f"{type(e).__name__}: {e}",
        )

    image_results = [
        ImageResult(
            imageName=r["image_name"],
            resultRelativePath=_to_relative(Path(r["analysis_image"]).parent / "result.json"),
            analysisRelativePath=_to_relative(r["analysis_image"]),
            result=_relativize_result(r),
        )
        for r in results
    ]
    logger.info(
        f"{log_prefix}완료: 분석 {len(results)}장 / 건너뜀 {skipped}장 / 실패 {len(failed_images)}장 "
        f"(검출 {sum(1 for r in results if r['detected'])}장)"
    )
    return AnalyzeResponse(
        status="SUCCEEDED",
        deviceId=req.deviceId,
        analyzedCount=len(results),
        skippedCount=skipped,
        failedImages=failed_images,
        summaryRelativePath=summary_rel,
        results=image_results,
    )
