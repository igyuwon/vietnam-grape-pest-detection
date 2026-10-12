"""
클래스별 폴더를 train/val/test = 8:1:1 로 분할 (stratified)

[변경 전]
  cts_koica_dataset/
    Powdery Mildew/*.jpg
    Healthy/*.jpg
    ...

[변경 후]
  cts_koica_dataset/
    train/Powdery Mildew/*.jpg
    val/Powdery Mildew/*.jpg
    test/Powdery Mildew/*.jpg
    ...
"""
import shutil
import random
from pathlib import Path

# ===== 설정 =====
ROOT = Path("/mnt/nas1/Datasets_modified/cts_koica_dataset")
RATIOS = (0.8, 0.1, 0.1)   # train, val, test
SEED = 42
MOVE = False               # True=이동(원본 삭제), False=복사(원본 유지). 안전하게 복사 권장
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = ("train", "val", "test")
# ================

def main():
    random.seed(SEED)
    assert abs(sum(RATIOS) - 1.0) < 1e-9, "비율 합이 1이어야 합니다"

    # 클래스 폴더 탐색 (train/val/test 제외)
    class_dirs = [
        d for d in ROOT.iterdir()
        if d.is_dir() and d.name not in SPLIT_NAMES
    ]
    if not class_dirs:
        print("분할할 클래스 폴더가 없습니다. 이미 분할되었거나 경로를 확인하세요.")
        return

    print(f"발견한 클래스 {len(class_dirs)}개: {[d.name for d in class_dirs]}\n")

    op = shutil.move if MOVE else shutil.copy2
    total = {"train": 0, "val": 0, "test": 0}

    for cls_dir in class_dirs:
        # 이미지 수집
        images = [p for p in cls_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXTS]
        random.shuffle(images)

        n = len(images)
        n_train = int(n * RATIOS[0])
        n_val = int(n * RATIOS[1])
        # 나머지 전부 test (반올림 누락 방지)
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split, files in splits.items():
            dst_dir = ROOT / split / cls_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in files:
                op(str(src), str(dst_dir / src.name))
            total[split] += len(files)

        print(f"[{cls_dir.name}] 총 {n}장 "
              f"-> train {len(splits['train'])} / "
              f"val {len(splits['val'])} / test {len(splits['test'])}")

        # MOVE 모드면 비워진 원본 클래스 폴더 삭제
        if MOVE and not any(cls_dir.iterdir()):
            cls_dir.rmdir()

    print(f"\n완료. train {total['train']} / val {total['val']} / test {total['test']}")
    print(f"모드: {'이동(원본 삭제)' if MOVE else '복사(원본 유지)'}")

if __name__ == "__main__":
    main()