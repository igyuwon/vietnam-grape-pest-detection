"""
/mnt/nas3_cts/resize 아래 기종(device)별 이미지/라벨로부터 YOLO 학습셋을 구성한다.

원본 데이터 구조:
    이미지: RESIZE_IMAGES_ROOT/<device>/<date>/<name>.jpg   (날짜별 폴더)
    라벨  : RESIZE_LABELS_ROOT/<device>/<name>.txt           (날짜 폴더 없이 평면 구조)
            RESIZE_LABELS_ROOT/<device>/classes.txt          (기종별 클래스 이름 목록)

규칙:
    - 라벨 .txt 파일이 존재하는 이미지만 학습에 포함한다.
      (파일이 없으면 "라벨링 안 됨"으로 간주하여 제외 — 실제로 잘못된/불량 이미지가 많이 섞여 있음)
    - 라벨 .txt 파일이 존재하지만 내용이 비어 있으면(0바이트) "객체 없음"으로 확인된
      정상 negative 샘플이므로 포함한다.
    - 기종마다 classes.txt 순서/구성이 다를 수 있으므로 클래스 "이름" 기준으로
      전체 기종을 아우르는 통합 클래스 목록을 만들고, 기종별 로컬 인덱스를
      통합 인덱스로 재매핑한 뒤 라벨을 새로 써서 저장한다.
    - classes.txt 자체가 없는 기종은 라벨을 해독할 방법이 없으므로 통째로 제외한다.
    - 파일명이 기종 간에 겹칠 수 있어(동일한 capture_* 타임스탬프 규칙 재사용) 출력 시
      <device>/<name> 구조로 네임스페이스를 유지한다.
    - 기종별 표본 수 편차가 크므로(8장 ~ 1000장 이상) train/val/test 분할은
      기종 단위로 먼저 섞고 나눈 뒤 합치는 방식(계층 분할)을 사용해 소수 기종도
      val/test에 표본이 남도록 한다.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = ("train", "val", "test")


@dataclass
class DeviceStats:
    device: str
    total_images: int = 0
    labeled_images: int = 0
    unlabeled_excluded: int = 0
    empty_label_images: int = 0
    skipped_no_classes: bool = False
    class_name_overrides: List[str] = field(default_factory=list)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _load_classes(labels_device_dir: Path) -> Optional[List[str]]:
    classes_path = labels_device_dir / "classes.txt"
    if not classes_path.exists():
        return None
    names = [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return names or None


def discover_devices(images_root: Path, only: Optional[List[str]] = None) -> List[str]:
    devices = sorted(
        d.name for d in images_root.iterdir() if d.is_dir()
    )
    if only:
        devices = [d for d in devices if d in set(only)]
    return devices


def build_global_classes(
    labels_root: Path, devices: List[str]
) -> Tuple[List[str], Dict[str, Dict[int, int]], List[str]]:
    """이름 기준 통합 클래스 목록과 기종별 (로컬 idx -> 전역 idx) 매핑을 만든다."""
    global_names: List[str] = []
    name_to_global: Dict[str, int] = {}
    per_device_map: Dict[str, Dict[int, int]] = {}
    skipped_devices: List[str] = []

    for device in devices:
        local_names = _load_classes(labels_root / device)
        if local_names is None:
            skipped_devices.append(device)
            continue
        idx_map: Dict[int, int] = {}
        for local_idx, name in enumerate(local_names):
            if name not in name_to_global:
                name_to_global[name] = len(global_names)
                global_names.append(name)
            idx_map[local_idx] = name_to_global[name]
        per_device_map[device] = idx_map

    return global_names, per_device_map, skipped_devices


def _remap_label_lines(
    lines: List[str], idx_map: Dict[int, int], device: str, label_path: Path
) -> List[str]:
    out: List[str] = []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            print(f"  [WARN] 형식이 이상한 라벨 라인 무시: {label_path} -> '{line.strip()}'")
            continue
        try:
            local_idx = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            print(f"  [WARN] 숫자 변환 실패, 라벨 라인 무시: {label_path} -> '{line.strip()}'")
            continue
        global_idx = idx_map.get(local_idx)
        if global_idx is None:
            print(
                f"  [WARN] {device}: classes.txt 범위를 벗어난 클래스 idx={local_idx} "
                f"({label_path}) -> 라인 무시"
            )
            continue
        out.append(f"{global_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def _gather_device_samples(
    images_root: Path, labels_root: Path, device: str
) -> Tuple[List[Tuple[Path, Path]], DeviceStats]:
    """해당 기종에서 라벨(.txt)이 실제로 존재하는 이미지만 (image, label) 쌍으로 반환."""
    stats = DeviceStats(device=device)
    device_images_dir = images_root / device
    device_labels_dir = labels_root / device

    all_images = sorted(
        p for p in device_images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    stats.total_images = len(all_images)

    pairs: List[Tuple[Path, Path]] = []
    for img_path in all_images:
        label_path = device_labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            stats.unlabeled_excluded += 1
            continue
        stats.labeled_images += 1
        if label_path.stat().st_size == 0:
            stats.empty_label_images += 1
        pairs.append((img_path, label_path))

    return pairs, stats


def _split_indices(n: int, train_ratio: float, val_ratio: float, seed: int) -> Tuple[List[int], List[int], List[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def _link_or_copy_image(src: Path, dst: Path, use_symlink: bool) -> None:
    _ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlink:
        os.symlink(src.resolve(), dst)
    else:
        import shutil
        shutil.copy2(src, dst)


def build_dataset(
    images_root: Path,
    labels_root: Path,
    split_root: Path,
    devices: Optional[List[str]] = None,
    train_ratio: float = 0.9,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
    seed: int = 42,
    use_symlink: bool = True,
) -> Dict[str, object]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train/val/test 비율의 합은 1.0이어야 합니다.")

    all_devices = discover_devices(images_root, only=devices)
    global_names, per_device_map, skipped_devices = build_global_classes(labels_root, all_devices)

    for device in skipped_devices:
        print(f"[SKIP] {device}: labels/classes.txt 없음 -> 라벨 해독 불가, 기종 전체 제외")

    device_stats: List[DeviceStats] = []
    train_pairs: List[Tuple[str, Path, Path]] = []
    val_pairs: List[Tuple[str, Path, Path]] = []
    test_pairs: List[Tuple[str, Path, Path]] = []

    for device in all_devices:
        if device not in per_device_map:
            continue
        pairs, stats = _gather_device_samples(images_root, labels_root, device)
        device_stats.append(stats)
        print(
            f"[SCAN] {device}: 전체 {stats.total_images}장 | "
            f"라벨됨 {stats.labeled_images}장(빈 라벨 {stats.empty_label_images}장 포함) | "
            f"라벨 없어 제외 {stats.unlabeled_excluded}장"
        )
        if not pairs:
            continue

        tr_idx, va_idx, te_idx = _split_indices(len(pairs), train_ratio, val_ratio, seed)
        for i in tr_idx:
            train_pairs.append((device, *pairs[i]))
        for i in va_idx:
            val_pairs.append((device, *pairs[i]))
        for i in te_idx:
            test_pairs.append((device, *pairs[i]))

    def _place(pairs: List[Tuple[str, Path, Path]], split_name: str) -> None:
        out_img_dir = split_root / "images" / split_name
        out_lbl_dir = split_root / "labels" / split_name
        total = len(pairs)
        print(f"[PLACE {split_name}] {total}개 -> {out_img_dir}", flush=True)
        for i, (device, img_path, label_path) in enumerate(pairs, start=1):
            rel = Path(device) / img_path.name
            dst_img = out_img_dir / rel
            _link_or_copy_image(img_path, dst_img, use_symlink)

            lines = label_path.read_text(encoding="utf-8").splitlines() if label_path.stat().st_size else []
            remapped = _remap_label_lines(lines, per_device_map[device], device, label_path)
            dst_lbl = out_lbl_dir / rel.with_suffix(".txt")
            _ensure_dir(dst_lbl.parent)
            dst_lbl.write_text("\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8")

            if i == 1 or i % 500 == 0 or i == total:
                print(f"[PLACE {split_name}] 진행 {i}/{total}", flush=True)

    _place(train_pairs, "train")
    _place(val_pairs, "val")
    if test_ratio > 0:
        _place(test_pairs, "test")

    names = {i: n for i, n in enumerate(global_names)}
    report = {
        "images_root": str(images_root),
        "labels_root": str(labels_root),
        "split_root": str(split_root),
        "classes": names,
        "skipped_devices_no_classes_txt": skipped_devices,
        "counts": {
            "train": len(train_pairs),
            "val": len(val_pairs),
            "test": len(test_pairs),
        },
        "devices": [
            {
                "device": s.device,
                "total_images": s.total_images,
                "labeled_images": s.labeled_images,
                "unlabeled_excluded": s.unlabeled_excluded,
                "empty_label_images": s.empty_label_images,
            }
            for s in device_stats
        ],
    }
    _ensure_dir(split_root)
    (split_root / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 60)
    print(f"[통합 클래스 목록] {names}")
    total_img = sum(s.total_images for s in device_stats)
    total_lbl = sum(s.labeled_images for s in device_stats)
    total_excl = sum(s.unlabeled_excluded for s in device_stats)
    print(
        f"[전체 요약] 이미지 {total_img}장 중 라벨 있음 {total_lbl}장 학습 사용, "
        f"라벨 없어 제외 {total_excl}장"
    )
    print(f"[분할 결과] train={len(train_pairs)} val={len(val_pairs)} test={len(test_pairs)}")
    print(f"[리포트] {split_root / 'dataset_report.json'}")
    print("=" * 60)

    return {"names": names, "report": report}


def has_existing_split(split_root: Path) -> bool:
    for split_name in SPLIT_NAMES:
        d = split_root / "images" / split_name
        if d.exists() and any(d.rglob("*")):
            return True
    return False
