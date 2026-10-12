"""
/mnt/nas3_cts/resize 이미지/라벨로 YOLO 탐지 모델을 학습한다.

라벨(.txt)이 없는 이미지(=아직 검수 안 됨, 잘못된 이미지가 섞여 있을 수 있음)는
resize_dataset_builder.build_dataset() 단계에서 자동으로 제외된다.
"""
from pathlib import Path
import torch

from src.utils.config_loader import load_config
from src.training.resize_dataset_builder import build_dataset, has_existing_split
from src.training.yolo_yaml import write_yolo_yaml
from src.training.yolo_trainer import train_yolo, validate_yolo, export_best, export_val_predictions


def main():
    config_path = Path(__file__).resolve().parents[1] / "config" / "config_for_train_resize.yaml"
    config = load_config(str(config_path))

    device = config.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용할 디바이스: {device}")

    images_root = Path(config["RESIZE_IMAGES_ROOT"])
    labels_root = Path(config["RESIZE_LABELS_ROOT"])
    devices = config.get("DEVICES") or None

    run_name = config.get("RUN_NAME", "grape_detect_resize_exp1")
    split_parent = Path(config.get("SPLIT_PARENT_DIR", images_root.parent))
    split_root = split_parent / "splits" / run_name

    run_project_dir = Path(config.get("RUN_PROJECT_DIR", split_parent / "yolo_runs"))
    run_project_dir.mkdir(parents=True, exist_ok=True)

    final_best_dir = Path(config.get("FINAL_BEST_DIR", split_parent / "models_final"))
    final_best_dir.mkdir(parents=True, exist_ok=True)

    force_rebuild = bool(config.get("FORCE_REBUILD_SPLIT", False))
    if not force_rebuild and has_existing_split(split_root):
        print(f"[Dataset 스킵] 이미 구성된 split 이 존재합니다: {split_root}")
        import json
        report = json.loads((split_root / "dataset_report.json").read_text(encoding="utf-8"))
        names = {int(k): v for k, v in report["classes"].items()}
    else:
        print(f"[Dataset 구성] {images_root} (+labels: {labels_root}) -> {split_root}")
        result = build_dataset(
            images_root=images_root,
            labels_root=labels_root,
            split_root=split_root,
            devices=devices,
            train_ratio=float(config.get("TRAIN_RATIO", 0.9)),
            val_ratio=float(config.get("VAL_RATIO", 0.1)),
            test_ratio=float(config.get("TEST_RATIO", 0.0)),
            seed=int(config.get("SPLIT_SEED", 42)),
            use_symlink=bool(config.get("USE_SYMLINK", True)),
        )
        names = result["names"]

    generated_yaml_path = split_root / "dataset_split.yaml"
    write_yolo_yaml(generated_yaml_path, split_root, names)

    model, run_dir, _ = train_yolo(
        model_path=config["DETECTION_MODEL_PATH"],
        data_yaml=str(generated_yaml_path),
        device=device,
        epochs=int(config.get("EPOCHS", 300)),
        imgsz=int(config.get("IMGSZ", 640)),
        batch=int(config.get("BATCH", 4)),
        run_project_dir=run_project_dir,
        run_name=run_name,
        save_period=int(config.get("SAVE_PERIOD", 10)),
        amp=bool(config.get("AMP", True)),
        cache=str(config.get("CACHE", "disk")),
        close_mosaic=int(config.get("CLOSE_MOSAIC", 15)),
        rect=bool(config.get("RECT", True)),
        workers=int(config.get("WORKERS", 8)),
        copy_paste=float(config.get("COPY_PASTE", 0.0)),
        nbs=int(config.get("NBS", 64)),
        cls=float(config.get("CLS_LOSS", 0.5)),
    )

    validate_yolo(
        model=model,
        data_yaml=str(generated_yaml_path),
        run_project_dir=run_project_dir,
        run_name=run_name,
    )

    export_val_predictions(
        model=model,
        data_yaml=str(generated_yaml_path),
        out_dir=run_project_dir / f"{run_name}_val",
        conf=float(config.get("VAL_EXPORT_CONF", 0.25)),
    )

    best_path = export_best(run_dir=run_dir, final_best_dir=final_best_dir, run_name=run_name)
    if best_path:
        print(f"[BEST 저장] {best_path}")
    else:
        print(f"[경고] best.pt를 찾지 못했습니다: {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
