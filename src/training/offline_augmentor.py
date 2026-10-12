"""
소수 클래스 대상 오프라인 데이터 증강 스크립트.
지정한 클래스가 포함된 학습 이미지에 대해 flip/rotate/brightness 변환을 적용하고
증강된 이미지와 라벨을 split의 train 디렉토리에 저장한다.
"""
from __future__ import annotations

import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# YOLO 라벨 변환: (cx, cy, w, h) → 변환 후 (cx, cy, w, h)
def _hflip_box(cx, cy, w, h):
    return 1 - cx, cy, w, h

def _vflip_box(cx, cy, w, h):
    return cx, 1 - cy, w, h

def _rot90_box(cx, cy, w, h):   # 시계방향 90°
    return 1 - cy, cx, h, w

def _rot180_box(cx, cy, w, h):
    return 1 - cx, 1 - cy, w, h

def _rot270_box(cx, cy, w, h):  # 시계방향 270°
    return cy, 1 - cx, h, w


def _transform_labels(lines: List[str], box_fn) -> List[str]:
    out = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls = parts[0]
        cx, cy, w, h = map(float, parts[1:])
        cx, cy, w, h = box_fn(cx, cy, w, h)
        out.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def _adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


AUGMENTATIONS = [
    ("hflip",  lambda img: cv2.flip(img, 1),                                 _hflip_box),
    ("rot90",  lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),         _rot90_box),
    ("rot270", lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),  _rot270_box),
]


def augment_split_train(
    split_root: Path,
    target_classes: List[int],
) -> None:
    img_train = split_root / "images" / "train"
    lbl_train = split_root / "labels" / "train"

    img_files = sorted([p for p in img_train.iterdir() if p.suffix.lower() in IMG_EXTS])

    target_set = set(str(c) for c in target_classes)
    qualified: List[Tuple[Path, Path]] = []

    for img_path in img_files:
        lbl_path = lbl_train / img_path.with_suffix(".txt").name
        if not lbl_path.exists():
            continue
        lines = lbl_path.read_text().strip().splitlines()
        classes_in_file = {line.split()[0] for line in lines if line.strip()}
        if classes_in_file & target_set:
            qualified.append((img_path, lbl_path))

    print(f"[Augment] 대상 이미지: {len(qualified)}장 (클래스 {target_classes} 포함)")

    added = 0
    for img_path, lbl_path in qualified:
        img = cv2.imread(str(img_path.resolve()))
        if img is None:
            print(f"  [SKIP] 이미지 읽기 실패: {img_path}")
            continue
        lines = lbl_path.resolve().read_text().strip().splitlines()

        for aug_name, img_fn, box_fn in AUGMENTATIONS:
            aug_img = img_fn(img)
            aug_lines = _transform_labels(lines, box_fn)

            stem = img_path.stem
            suffix = img_path.suffix
            out_img = img_train / f"{stem}__{aug_name}{suffix}"
            out_lbl = lbl_train / f"{stem}__{aug_name}.txt"

            if out_img.exists():
                continue

            cv2.imwrite(str(out_img), aug_img)
            out_lbl.write_text("\n".join(aug_lines) + "\n")
            added += 1

    print(f"[Augment] 완료: {added}개 파일 추가 (이미지 + 라벨)")


if __name__ == "__main__":
    from src.utils.config_loader import load_config

    cfg = load_config("config/config_for_train.yaml")
    split_parent = Path(cfg["SPLIT_PARENT_DIR"])
    run_name = cfg["RUN_NAME"]
    split_root = split_parent / "splits" / run_name
    target_classes = [int(c) for c in cfg.get("AUG_TARGET_CLASSES", [1, 4])]

    print(f"[Augment] split_root: {split_root}")
    augment_split_train(split_root, target_classes)
