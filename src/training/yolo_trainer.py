import csv
import shutil
from pathlib import Path
from typing import Optional, Union

import yaml
from ultralytics import YOLO


def train_yolo(
    model_path: str,
    data_yaml: str,
    device: str,
    epochs: int,
    imgsz: Optional[int],
    batch: Optional[int],
    run_project_dir: Path,
    run_name: str,
    save_period: int = 10,

    # ===== 추천 셋 B 기본 옵션(필요 시 config로 override 가능) =====
    amp: bool = True,
    cache: Union[bool, str] = "disk",   # True/'ram'/'disk'/False :contentReference[oaicite:4]{index=4}
    close_mosaic: int = 15,             # 후반 mosaic 종료 :contentReference[oaicite:5]{index=5}
    rect: bool = True,                  # 비율 유지 학습(데이터에 따라 득/실) :contentReference[oaicite:6]{index=6}
    workers: int = 8,
    copy_paste: float = 0.0,            # 객체 copy-paste 증강 확률
    nbs: int = 64,                      # nominal batch size (gradient accumulation 기준)
    cls: float = 0.5,                   # classification loss gain (default 0.5)
):
    """
    Ultralytics Train mode settings:
    - amp, cache, close_mosaic, rect, workers 등은 Ultralytics train 설정에 포함됩니다. :contentReference[oaicite:7]{index=7}
    """

    # 추천 셋 B 기본값 적용(호출부/설정에서 None이면 default 사용)
    imgsz = int(imgsz) if imgsz is not None else 960
    batch = int(batch) if batch is not None else 2

    # project/name 경로는 main에서 생성해도 되고, 여기서 한번 더 방어적으로 생성해도 됩니다.
    run_project_dir.mkdir(parents=True, exist_ok=True)
    (run_project_dir / run_name).mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)
    #model = YOLO("yolo11x.pt")
    results = model.train(
        data=data_yaml,
        epochs=int(epochs),
        imgsz=imgsz,
        batch=batch,
        device=device,

        project=str(run_project_dir),
        name=run_name,
        exist_ok=True,

        # 저장/평가
        save=True,
        save_period=int(save_period),
        val=True,
        plots=True,

        # ===== 추천 셋 B 옵션 =====
        amp=amp,
        cache=cache,
        close_mosaic=close_mosaic,
        rect=rect,
        workers=int(workers),
        copy_paste=float(copy_paste),
        nbs=int(nbs),
        cls=float(cls),
    )
    run_dir = Path(model.trainer.save_dir)
    return model, run_dir, results


def validate_yolo(
    model: YOLO,
    data_yaml: str,
    run_project_dir: Path,
    run_name: str,
    plots: bool = True,
):
    # Val mode에서도 project/name을 지정해 결과를 분리 저장
    return model.val(
        data=data_yaml,
        split="val",
        project=str(run_project_dir),
        name=f"{run_name}_val",
        exist_ok=True,
        plots=plots,
    )


def export_val_predictions(
    model: YOLO,
    data_yaml: str,
    out_dir: Path,
    conf: float = 0.25,
) -> Path:
    """
    validation(val) 이미지 각각에 대해 탐지 결과를 뽑아 CSV로 저장한다.
    행 단위: 이미지 경로 / 라벨(클래스 id) / 병충해 정보(클래스 이름) / 확신도(%)
    검출이 하나도 없는 이미지도 한 줄로 남긴다(확신도 없이).
    """
    data_cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    val_dir = Path(data_cfg["path"]) / data_cfg["val"]
    names = {int(k): v for k, v in data_cfg["names"].items()}

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    val_images = sorted(
        str(p) for p in val_dir.rglob("*") if p.is_file() and p.suffix.lower() in img_exts
    )

    results = model.predict(source=val_images, conf=conf, save=False, verbose=False)

    rows = []
    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            rows.append({
                "image_path": r.path,
                "label": "",
                "disease_name": "(검출 없음)",
                "confidence_percent": "",
            })
            continue
        for cls_id, conf_score in zip(boxes.cls.tolist(), boxes.conf.tolist()):
            cls_id = int(cls_id)
            rows.append({
                "image_path": r.path,
                "label": cls_id,
                "disease_name": names.get(cls_id, str(cls_id)),
                "confidence_percent": round(conf_score * 100, 2),
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "val_predictions.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "disease_name", "confidence_percent"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[VAL 예측 저장] {out_csv} (총 {len(rows)}행)")
    return out_csv


def export_best(run_dir: Path, final_best_dir: Path, run_name: str) -> Optional[Path]:
    best_pt = run_dir / "weights" / "best.pt"
    final_best_dir.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        dst = final_best_dir / f"{run_name}_best.pt"
        shutil.copy2(best_pt, dst)
        return dst
    return None
