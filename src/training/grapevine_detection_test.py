from pathlib import Path
import yaml

from src.utils.config_loader import load_config
from src.utils.detection_evaluator import EvalConfig, run_evaluation

def main():
    cfg = load_config("config/config_for_test.yaml")

    run_project_dir = Path(cfg["RUN_PROJECT_DIR"])
    run_name = cfg["RUN_NAME"]
    final_best_dir = Path(cfg["FINAL_BEST_DIR"])

    # split_root는 보통 GENERATED_YAML_PATH가 가리키는 yaml에서 path로 복원 가능
    data_yaml = Path(cfg.get("GENERATED_YAML_PATH") or cfg["YAML_PATH"])
    with open(data_yaml, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    split_root = Path(y["path"])

    # 평가 대상 split (val/test 선택)
    eval_split = cfg.get("EVAL_SPLIT", "test")  # "val" or "test"
    images_dir = split_root / "images" / eval_split
    labels_dir = split_root / "labels" / eval_split

    eval_project_dir = Path(cfg.get("EVAL_PROJECT_DIR", run_project_dir / "eval_runs"))
    eval_name = cfg.get("EVAL_NAME", f"{run_name}_eval_{eval_split}")

    e = EvalConfig(
        data_yaml=data_yaml,
        images_dir=images_dir,
        labels_dir=labels_dir,
        run_project_dir=run_project_dir,
        run_name=run_name,
        final_best_dir=final_best_dir,
        eval_project_dir=eval_project_dir,
        eval_name=eval_name,
        predict_threshold=float(cfg.get("EVAL_PREDICT_THRESHOLD", 0.2)),
        iou_match_threshold=float(cfg.get("EVAL_IOU_THRESHOLD", 0.5)),
        save_visualizations=bool(cfg.get("EVAL_SAVE_VIS", True)),
    )

    run_evaluation(e)

if __name__ == "__main__":
    main()
