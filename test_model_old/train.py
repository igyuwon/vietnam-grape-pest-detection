"""
YOLO11 Classification 학습 - 얼리스탑 + 과적합 방지 + 로깅
실행: python /home/kevin/cts_koica/src/train.py
로그: /home/kevin/cts_koica/logs/train_YYYYMMDD_HHMMSS.log
"""
import logging
import sys
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

# ===== 경로 설정 =====
DATA_DIR = "/mnt/nas1/Datasets_modified/cts_koica/dataset"
PROJECT = "/mnt/nas1/Datasets_modified/cts_koica/model"
LOG_DIR = Path("/home/kevin/cts_koica/logs")

# ===== 학습 설정 =====
MODEL = "yolo11s-cls.pt"
EPOCHS = 200
IMGSZ = 1024
BATCH = 16
RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
NAME = f"yolo11s_cts_koica_1024_{RUN_STAMP}"   # 실행 시각으로 run 이름 구분


def setup_logger() -> logging.Logger:
    """콘솔 + 파일 동시 로깅 설정 (실행 날짜·시각 기준 파일명)"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"train_{RUN_STAMP}.log"

    logger = logging.getLogger("cts_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()   # 중복 핸들러 방지

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    logger.info(f"로그 파일: {log_file}")
    return logger


def main():
    logger = setup_logger()

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    logger.info("=" * 60)
    logger.info(f"학습 시작 | run = {NAME}")
    logger.info(f"torch {torch.__version__} | CUDA {torch.version.cuda} | device = {gpu}")
    logger.info(f"data   = {DATA_DIR}")
    logger.info(f"model  = {MODEL} | imgsz = {IMGSZ} | batch = {BATCH} | epochs = {EPOCHS}")
    logger.info(f"output = {PROJECT}/{NAME}")
    logger.info("얼리스탑 기준: val_top1 (patience=25)")
    logger.info("=" * 60)

    best_top1 = {"value": 0.0, "epoch": 0}

    try:
        model = YOLO(MODEL)

        def on_fit_epoch_end(trainer):
            """매 epoch 종료 시 epoch 평균 loss + val 지표 기록"""
            ep = trainer.epoch + 1
            m = trainer.metrics or {}
            top1 = m.get("metrics/accuracy_top1")
            top5 = m.get("metrics/accuracy_top5")
            lr = trainer.optimizer.param_groups[0]["lr"] if trainer.optimizer else None

            # epoch 평균 train loss (진행 바의 loss 컬럼과 동일, 안정적)
            avg_loss = None
            tloss = getattr(trainer, "tloss", None)
            if tloss is not None:
                avg_loss = float(tloss.mean()) if hasattr(tloss, "mean") else float(tloss)

            # 최고 val_top1 추적
            if top1 is not None and top1 > best_top1["value"]:
                best_top1["value"] = top1
                best_top1["epoch"] = ep

            parts = [f"[epoch {ep}/{EPOCHS}]"]
            if avg_loss is not None:
                parts.append(f"train_loss={avg_loss:.4f}")
            if top1 is not None:
                parts.append(f"val_top1={top1:.4f}")
            if top5 is not None:
                parts.append(f"val_top5={top5:.4f}")
            if lr is not None:
                parts.append(f"lr={lr:.6f}")
            parts.append(f"(best {best_top1['value']:.4f}@ep{best_top1['epoch']})")
            logger.info(" | ".join(parts))

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

        model.train(
            data=DATA_DIR,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=BATCH,
            device=device,
            project=PROJECT,
            name=NAME,
            patience=25,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            cos_lr=True,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            dropout=0.2,
            label_smoothing=0.1,
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.4,
            fliplr=0.5,
            flipud=0.5,
            degrees=15,
            translate=0.1,
            scale=0.4,
            erasing=0.3,
            auto_augment="randaugment",
            plots=True,
            seed=42,
            deterministic=True,
            workers=8,
            cache=False,
            amp=True,
            verbose=True,
        )

        metrics = model.val(split="val")
        logger.info("-" * 60)
        logger.info(f"[최종 VAL] top1 = {metrics.top1:.4f} | top5 = {metrics.top5:.4f}")
        logger.info(f"[최고 기록] val_top1 = {best_top1['value']:.4f} @ epoch {best_top1['epoch']}")
        logger.info(f"[저장] {PROJECT}/{NAME}/weights/best.pt")
        logger.info("학습 정상 완료")

    except Exception as e:
        logger.exception(f"학습 중 오류 발생: {e}")
        raise
    finally:
        logger.info("=" * 60)


if __name__ == "__main__":
    main()