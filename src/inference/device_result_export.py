"""
디바이스(사용자 촬영) 원본 이미지에 학습된 탐지 모델을 적용해 RESULT_ROOT 아래 디바이스 단위로 결과를 저장한다.

이미지별 저장물:
  - analysis.jpg : 원본 이미지 위에 검출 bbox를 그린 분석 이미지
  - crops/*.jpg  : 문제되는 부분(bbox)만 잘라낸 작은 이미지
  - result.json  : 검출 목록 + 병해충별 대응방안(같은 병해충이 여러 개면 대응방안은 한 번만)

모델은 resize_images.py 로 전처리된 타일(3264x2448 리사이즈 → 상/하 절반 → gamma 0.5)로 학습되었으므로
추론도 같은 전처리를 거친 뒤 bbox를 원본 좌표로 되돌린다.

실행: python -m src.inference.device_result_export  (프로젝트 루트에서)
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import colors

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import load_config
from src.utils.gamma_correction import apply_gamma_correction

_SOLUTION_HEADER_RE = re.compile(r"^(\d+)\.\s*(.+?)\s*/\s*(.+?)\s*(?:/\s*(.+?)\s*)?$")
_CAPTURE_TIME_RE = re.compile(r"(\d{8})T(\d{6})(\d{3})Z")


def load_solutions(path):
    """solution.txt → {class_id: {"name_en", "name_ko", "name_vi", "solutions": [...], "solutions_vi": [...]}}

    헤더: "번호. 영문명 / 한글명 / 베트남어명", 대응방안: "한국어 | 베트남어"
    """
    solutions = {}
    current = None
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _SOLUTION_HEADER_RE.match(line)
        if m:
            current = int(m.group(1))
            solutions[current] = {"name_en": m.group(2), "name_ko": m.group(3), "name_vi": m.group(4) or "",
                                  "solutions": [], "solutions_vi": []}
        elif current is not None:
            ko, _, vi = line.partition("|")
            solutions[current]["solutions"].append(ko.strip())
            solutions[current]["solutions_vi"].append(vi.strip())
    return solutions


def load_device_registry(path):
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {d["uploaderId"]: d for d in data.get("devices", [])}


def parse_capture_time(filename):
    """capture_20260622T082434712Z.jpg → ('20260622', '2026-06-22T08:24:34.712Z')"""
    m = _CAPTURE_TIME_RE.search(filename)
    if not m:
        return None, None
    date, hms, ms = m.groups()
    dt = datetime.strptime(date + hms, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return date, dt.strftime("%Y-%m-%dT%H:%M:%S.") + ms + "Z"


def preprocess(img_path, target_size, gamma):
    """학습 전처리(resize_images._process_image)와 동일하게 상/하 타일 2장을 만든다."""
    image = cv2.imread(str(img_path))
    if image is None:
        return None, []
    target_w, target_h = target_size
    resized = image
    if image.shape[1] != target_w or image.shape[0] != target_h:
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
    half_h = target_h // 2
    tiles = []
    for half in range(2):
        y1 = half * half_h
        y2 = target_h if half == 1 else half_h
        tiles.append((apply_gamma_correction(resized[y1:y2, :], gamma), y1))
    return image, tiles


def to_original_boxes(tile_results, tile_offsets, orig_shape, target_size):
    """타일 좌표 bbox → 원본 이미지 좌표 bbox 목록 [(cls, conf, [x1,y1,x2,y2]), ...]"""
    orig_h, orig_w = orig_shape[:2]
    sx = orig_w / target_size[0]
    sy = orig_h / target_size[1]
    dets = []
    for r, y_off in zip(tile_results, tile_offsets):
        if r.boxes is None:
            continue
        for (x1, y1, x2, y2), cls_id, conf in zip(
            r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()
        ):
            box = [
                max(0, round(x1 * sx)),
                max(0, round((y1 + y_off) * sy)),
                min(orig_w, round(x2 * sx)),
                min(orig_h, round((y2 + y_off) * sy)),
            ]
            dets.append((int(cls_id), float(conf), box))
    dets.sort(key=lambda d: d[1], reverse=True)
    return dets


def draw_analysis(image, dets, names):
    canvas = image.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, round(max(h, w) / 600))
    font_scale = max(0.6, max(h, w) / 2000)
    for cls_id, conf, (x1, y1, x2, y2) in dets:
        color = colors(cls_id, True)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = str(names.get(cls_id, cls_id))
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = y1 - 4 if y1 - th - baseline - 4 >= 0 else y1 + th + baseline + 4
        tx = max(0, min(x1, w - tw))
        cv2.rectangle(canvas, (tx, ty - th - baseline), (tx + tw, ty + baseline), color, -1)
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas


def crop_with_pad(image, box, pad_ratio):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px = round((x2 - x1) * pad_ratio)
    py = round((y2 - y1) * pad_ratio)
    return image[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


def save_image_result(img_path, device_id, image, dets, out_dir, names, solutions, pad_ratio):
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    if crops_dir.exists():
        for old in crops_dir.glob("*.jpg"):
            old.unlink()

    analysis_path = out_dir / "analysis.jpg"
    cv2.imwrite(str(analysis_path), draw_analysis(image, dets, names))

    detections = []
    diseases = {}
    for idx, (cls_id, conf, box) in enumerate(dets):
        crops_dir.mkdir(exist_ok=True)
        crop_path = crops_dir / f"{idx:02d}_{names.get(cls_id, cls_id).replace(' ', '_')}.jpg"
        cv2.imwrite(str(crop_path), crop_with_pad(image, box, pad_ratio))

        info = solutions.get(cls_id, {})
        detections.append({
            "id": idx,
            "class_id": cls_id,
            "class_name": names.get(cls_id, str(cls_id)),
            "name_ko": info.get("name_ko", ""),
            "name_vi": info.get("name_vi", ""),
            "confidence": round(conf, 4),
            "bbox": box,
            "crop_image": str(crop_path),
        })

        # 같은 병해충이 여러 개 검출되어도 대응방안은 병해충 단위로 한 번만 전달
        d = diseases.setdefault(cls_id, {
            "class_id": cls_id,
            "class_name": names.get(cls_id, str(cls_id)),
            "name_ko": info.get("name_ko", ""),
            "name_vi": info.get("name_vi", ""),
            "count": 0,
            "max_confidence": 0.0,
            "detection_ids": [],
            "solutions": info.get("solutions", []),
            "solutions_vi": info.get("solutions_vi", []),
        })
        d["count"] += 1
        d["max_confidence"] = max(d["max_confidence"], round(conf, 4))
        d["detection_ids"].append(idx)

    date, captured_at = parse_capture_time(img_path.name)
    result = {
        "device_id": device_id,
        "image_name": img_path.name,
        "source_image": str(img_path),
        "captured_at": captured_at,
        "analysis_image": str(analysis_path),
        "detected": bool(dets),
        "detections": detections,
        "diseases": sorted(diseases.values(), key=lambda d: d["max_confidence"], reverse=True),
    }
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def image_out_dir(result_root, device_id, img_path):
    date, _ = parse_capture_time(img_path.name)
    return result_root / device_id / (date or "unknown_date") / img_path.stem


def write_device_summary(result_root, device_id, registry):
    """디바이스 폴더 아래 모든 이미지 result.json을 모아 디바이스 단위 result.json으로 저장."""
    device_dir = result_root / device_id
    images = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(device_dir.glob("*/*/result.json"))
    ]
    images.sort(key=lambda r: r.get("captured_at") or "")
    reg = registry.get(device_id, {})
    summary = {
        "device_id": device_id,
        "uploader_name": reg.get("uploaderName"),
        "device_model": (reg.get("deviceInfo") or {}).get("model"),
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "image_count": len(images),
        "detected_image_count": sum(1 for r in images if r["detected"]),
        "images": images,
    }
    (device_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_resources(config):
    """config 기준으로 탐지 모델 · 클래스명 · 대응방안을 로드한다. (CLI / API 공용)"""
    solution_path = Path(config["SOLUTION_PATH"])
    if not solution_path.is_absolute():
        solution_path = PROJECT_ROOT / solution_path
    solutions = load_solutions(solution_path)

    model = YOLO(config["DETECTION_MODEL_PATH"])
    names = {int(k): v for k, v in model.names.items()}
    missing = sorted(set(names) - set(solutions))
    if missing:
        print(f"[경고] solution.txt에 대응방안이 없는 클래스: {missing}")
    return model, names, solutions


def analyze_batch(model, batch_paths, device_id, result_root, names, solutions, config, pool):
    """이미지 묶음을 전처리 → 추론 → 이미지별 결과 저장. (result 목록, 로드 실패 경로 목록) 반환"""
    target_size = tuple(config.get("TARGET_SIZE", [3264, 2448]))
    gamma = float(config.get("GAMMA", 0.5))
    pad_ratio = float(config.get("CROP_PAD_RATIO", 0.1))

    loaded = list(pool.map(lambda p: preprocess(p, target_size, gamma), batch_paths))
    valid = [(p, img, tiles) for p, (img, tiles) in zip(batch_paths, loaded) if img is not None]
    failed = [p for p, (img, _) in zip(batch_paths, loaded) if img is None]
    if not valid:
        return [], failed

    tile_imgs = [t for _, _, tiles in valid for t, _ in tiles]
    results = model.predict(
        source=tile_imgs,
        conf=float(config.get("CONF", 0.25)),
        iou=float(config.get("IOU", 0.7)),
        imgsz=int(config.get("IMGSZ", 640)),
        device=str(config.get("DEVICE", "0")),
        save=False,
        verbose=False,
    )

    saved = []
    offset = 0
    for p, img, tiles in valid:
        tile_results = results[offset:offset + len(tiles)]
        offset += len(tiles)
        dets = to_original_boxes(tile_results, [y for _, y in tiles], img.shape, target_size)
        saved.append(save_image_result(p, device_id, img, dets, image_out_dir(result_root, device_id, p),
                                       names, solutions, pad_ratio))
    return saved, failed


def main():
    config = load_config(str(PROJECT_ROOT / "src" / "config" / "config_for_result.yaml"))

    images_root = Path(config["IMAGES_ROOT"])
    result_root = Path(config["RESULT_ROOT"])
    overwrite = bool(config.get("OVERWRITE", False))
    batch_images = int(config.get("BATCH_IMAGES", 8))

    model, names, solutions = load_resources(config)
    registry = load_device_registry(config.get("DEVICE_REGISTRY", images_root / "_device-registry.json"))

    devices = config.get("DEVICES") or sorted(p.name for p in images_root.iterdir() if p.is_dir())

    for device_id in devices:
        device_dir = images_root / device_id
        all_images = sorted(p for p in device_dir.glob("*.jpg") if p.is_file())
        todo = [p for p in all_images
                if overwrite or not (image_out_dir(result_root, device_id, p) / "result.json").exists()]
        print(f"[{device_id}] 전체 {len(all_images)}장 / 분석 대상 {len(todo)}장")

        with ThreadPoolExecutor(max_workers=int(config.get("LOAD_WORKERS", 4))) as pool:
            for start in range(0, len(todo), batch_images):
                _, failed = analyze_batch(model, todo[start:start + batch_images], device_id,
                                          result_root, names, solutions, config, pool)
                for p in failed:
                    print(f"  ⚠️ 이미지 로드 실패: {p}")
                print(f"  [{min(start + batch_images, len(todo))}/{len(todo)}]")

        if (result_root / device_id).exists():
            summary = write_device_summary(result_root, device_id, registry)
            print(f"  → {result_root / device_id / 'result.json'} "
                  f"(이미지 {summary['image_count']}장, 검출 {summary['detected_image_count']}장)")


if __name__ == "__main__":
    main()
