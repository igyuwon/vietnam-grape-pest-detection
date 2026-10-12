import os
import random
import shutil
from pathlib import Path
from typing import List, Set

IMG_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def list_images(images_dir: Path) -> List[Path]:
    files: List[Path] = []
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return sorted(files)

def has_existing_split(split_root: Path) -> bool:
    checks = [
        split_root / "images" / "train",
        split_root / "images" / "val",
        split_root / "images" / "test",
    ]
    for d in checks:
        if d.exists() and any(d.rglob("*")):
            return True
    return False

def copy_or_symlink(src: Path, dst: Path, use_symlink: bool) -> None:
    ensure_dir(dst.parent)
    if use_symlink:
        if dst.exists():
            dst.unlink()
        os.symlink(src, dst)
    else:
        shutil.copy2(src, dst)

def split_dataset(
    dataset_root: Path,
    split_root: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    use_symlink: bool = True,
) -> None:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("ratio 합은 1.0이어야 합니다.")

    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labels"

    if not images_dir.exists():
        raise FileNotFoundError(f"images 폴더가 없습니다: {images_dir}")

    all_images = list_images(images_dir)
    if not all_images:
        raise RuntimeError(f"images 폴더에 이미지가 없습니다: {images_dir}")

    print(
        "[Split 시작] root={root}, images={images}, labels={labels}, total={total}, "
        "train={train_ratio}, val={val_ratio}, test={test_ratio}, "
        "seed={seed}, symlink={symlink}".format(
            root=dataset_root,
            images=images_dir,
            labels=labels_dir if labels_dir.exists() else "(missing)",
            total=len(all_images),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            symlink=use_symlink,
        ),
        flush=True,
    )

    random.seed(seed)
    random.shuffle(all_images)

    n = len(all_images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_list = all_images[:n_train]
    val_list = all_images[n_train:n_train + n_val]
    test_list = all_images[n_train + n_val:]

    out_img_train = split_root / "images" / "train"
    out_img_val   = split_root / "images" / "val"
    out_img_test  = split_root / "images" / "test"

    out_lbl_train = split_root / "labels" / "train"
    out_lbl_val   = split_root / "labels" / "val"
    out_lbl_test  = split_root / "labels" / "test"

    for d in [out_img_train, out_img_val, out_img_test, out_lbl_train, out_lbl_val, out_lbl_test]:
        ensure_dir(d)

    def place(items: List[Path], out_img_dir: Path, out_lbl_dir: Path, split_name: str) -> None:
        total_items = len(items)
        print(f"[Split {split_name}] start: {total_items} files -> {out_img_dir}", flush=True)
        for idx, img_path in enumerate(items, start=1):
            rel = img_path.relative_to(images_dir)
            dst_img = out_img_dir / rel
            copy_or_symlink(img_path, dst_img, use_symlink)

            if labels_dir.exists():
                lbl_path = labels_dir / rel.with_suffix(".txt")
                if lbl_path.exists():
                    dst_lbl = out_lbl_dir / rel.with_suffix(".txt")
                    copy_or_symlink(lbl_path, dst_lbl, use_symlink)
            if idx == 1 or idx % 500 == 0 or idx == total_items:
                print(f"[Split {split_name}] progress: {idx}/{total_items}", flush=True)

    place(train_list, out_img_train, out_lbl_train, "train")
    place(val_list,   out_img_val,   out_lbl_val, "val")
    place(test_list,  out_img_test,  out_lbl_test, "test")

    print(
        f"[Split 완료] total={n}, train={len(train_list)}, val={len(val_list)}, test={len(test_list)}",
        flush=True,
    )
    print(f"[Split 경로] {split_root}", flush=True)
