from pathlib import Path
import torch

from src.utils.config_loader import load_config
from src.training.dataset_splitter import has_existing_split, split_dataset
from src.training.yolo_yaml import write_yolo_yaml
from src.training.yolo_trainer import train_yolo, validate_yolo, export_best
from src.training.offline_augmentor import augment_split_train

def main():
    print(f"Allocated Memory: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")  # :contentReference[oaicite:9]{index=9}
    print(f"Reserved Memory: {torch.cuda.memory_reserved() / 1024 ** 2:.2f} MB")    # :contentReference[oaicite:10]{index=10}

    config = load_config("config/config_for_train.yaml")

    device = config.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용할 디바이스: {device}")

    # names 로딩용 기존 YAML
    names = config["names"]

    # 원본 데이터 루트(unsplit)
    dataset_root = Path(config.get("DATASET_ROOT", None))

    run_name = config.get("RUN_NAME", "grape_detect_exp1")
    # 분리 저장 부모 폴더
    split_parent = Path(config.get("SPLIT_PARENT_DIR", dataset_root))
    split_root = split_parent / "splits" / run_name

    # 학습 결과 저장
    run_project_dir = Path(config.get("RUN_PROJECT_DIR", split_parent / "yolo_runs"))
    run_project_dir.mkdir(parents=True, exist_ok=True)
    run_run_dir = run_project_dir / run_name
    run_run_dir.mkdir(parents=True, exist_ok=True)
    
    # best 복사 위치
    final_best_dir = Path(config.get("FINAL_BEST_DIR", split_parent / "models_final"))
    final_best_dir.mkdir(parents=True, exist_ok=True)

    # (1) split (없으면 생성 / 있으면 스킵)
    if has_existing_split(split_root):
        print(f"[Split 스킵] 이미 분리 데이터가 존재합니다: {split_root}")
    else:
        print(f"[Split 시작] {dataset_root} -> {split_root}")
        split_dataset(
            dataset_root=dataset_root,
            split_root=split_root,
            train_ratio=float(config.get("TRAIN_RATIO", 0.8)),
            val_ratio=float(config.get("VAL_RATIO", 0.1)),
            test_ratio=float(config.get("TEST_RATIO", 0.1)),
            seed=int(config.get("SPLIT_SEED", 42)),
            use_symlink=bool(config.get("USE_SYMLINK", True)),
        )
        target_classes = [int(c) for c in config.get("AUG_TARGET_CLASSES", [])]
        if target_classes:
            augment_split_train(split_root, target_classes)

    # (2) dataset YAML 생성
    generated_yaml_path = Path(config.get("GENERATED_YAML_PATH", split_root / "dataset_split.yaml"))
    write_yolo_yaml(generated_yaml_path, split_root, names)

    # (3) train
    model, run_dir, _ = train_yolo(
        model_path=config["DETECTION_MODEL_PATH"],
        data_yaml=str(generated_yaml_path),
        device=device,
        epochs=int(config.get("EPOCHS", 75)),
        imgsz=int(config.get("IMGSZ", 640)),
        batch=int(config.get("BATCH", 8)),
        run_project_dir=run_project_dir,
        run_name=run_name,
        save_period=int(config.get("SAVE_PERIOD", 10)),
        amp=bool(config.get("AMP", True)),
        cache=str(config.get("CACHE","disk")),
        close_mosaic=int(config.get("CLOSE_MOSAIC",15)),
        rect=bool(config.get("RECT",True)),
        workers=int(config.get("WORKERS",8)),
        copy_paste=float(config.get("COPY_PASTE", 0.0)),
        nbs=int(config.get("NBS", 64)),
        cls=float(config.get("CLS_LOSS", 0.5)),
    )

    # (4) val (별도 저장)
    validate_yolo(
        model=model,
        data_yaml=str(generated_yaml_path),
        run_project_dir=run_project_dir,
        run_name=run_name,
    )

    # (5) best export
    best_path = export_best(run_dir=run_dir, final_best_dir=final_best_dir, run_name=run_name)
    if best_path:
        print(f"[BEST 저장] {best_path}")
    else:
        print(f"[경고] best.pt를 찾지 못했습니다: {run_dir / 'weights' / 'best.pt'}")

if __name__ == "__main__":
    main()
