"""
DATASET_ROOT(unsplit) 구성 스크립트 (학습 코드 수정 없이 데이터 경로만 연결)

config 기준:
    DATASET_ROOT = /mnt/nas3_cts/experiment/exp_img_data/output/total
    → split_dataset 가 이 폴더의 images/labels 를 읽어 train/val/test 로 분리

실제 데이터 위치:
    이미지: /mnt/nas3_cts/gamma_2x2/<device>/*.jpg
    라벨  : /mnt/nas3_cts/labels_2x2/<device>/*.txt

이 스크립트는 원본을 복사하지 않고 '디렉터리 심볼릭 링크'로
    total/images -> gamma_2x2
    total/labels -> labels_2x2
를 연결한다. images<->labels 의 상대경로(<device>/<name>)가 그대로 대응되므로
Ultralytics 및 대부분의 YOLO 스플리터가 라벨을 정상 인식한다.

한 번만 실행하면 되고, 이후에는 config 의 DATASET_ROOT 그대로 학습이 돌아간다.
"""

from pathlib import Path

GAMMA_2X2 = Path("/mnt/nas3_cts/gamma_2x2")
LABELS_2X2 = Path("/mnt/nas3_cts/labels_2x2")
DATASET_ROOT = Path("/mnt/nas3_cts/experiment/exp_img_data/output/total")


def _link_dir(src: Path, dst: Path):
    if not src.exists():
        raise FileNotFoundError(f"원본 경로가 없습니다: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.is_symlink():
        dst.unlink()                       # 기존 심볼릭 링크는 갱신
    elif dst.exists():
        raise FileExistsError(
            f"{dst} 가 실제 폴더/파일로 존재합니다. 내용 확인 후 직접 제거하세요."
        )

    dst.symlink_to(src.resolve(), target_is_directory=True)
    print(f"[link] {dst}  ->  {src.resolve()}")


def _count(root: Path, ext: str) -> int:
    return sum(1 for _ in root.rglob(f"*{ext}"))


def main():
    images_link = DATASET_ROOT / "images"
    labels_link = DATASET_ROOT / "labels"

    _link_dir(GAMMA_2X2, images_link)
    _link_dir(LABELS_2X2, labels_link)

    n_img = _count(images_link, ".jpg")
    n_lbl = _count(labels_link, ".txt")
    print(f"[check] DATASET_ROOT = {DATASET_ROOT}")
    print(f"[check] images(jpg) = {n_img},  labels(txt) = {n_lbl}")

    if n_img == 0:
        print("❌ 이미지가 0개입니다. gamma_2x2 경로/구조를 확인하세요.")
    elif n_img != n_lbl:
        print("⚠️ 이미지와 라벨 개수가 다릅니다. "
              "(라벨 없는 background 이미지가 있으면 정상일 수 있음)")
    else:
        print("✅ 준비 완료. 이제 학습 스크립트를 그대로 실행하면 됩니다.")


if __name__ == "__main__":
    main()
