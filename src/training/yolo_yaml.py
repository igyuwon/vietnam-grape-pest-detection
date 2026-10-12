from pathlib import Path
from typing import Dict, Any
import yaml

from .dataset_splitter import ensure_dir

def write_yolo_yaml(yaml_out: Path, split_root: Path, names: Dict[int, str]) -> None:
    """
    Ultralytics YOLO 데이터 YAML 형식: path/train/val/test/names
    - safe_dump 권장(안전) :contentReference[oaicite:3]{index=3}
    - allow_unicode=True 로 한글/특수문자 깨짐 방지 :contentReference[oaicite:4]{index=4}
    """
    data: Dict[str, Any] = {
        "path": str(split_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {int(k): v for k, v in names.items()},
    }
    ensure_dir(yaml_out.parent)
    with open(yaml_out, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
