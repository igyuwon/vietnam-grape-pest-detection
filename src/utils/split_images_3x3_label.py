import os
import sys
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gamma_correction import apply_gamma_correction

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def _read_yolo_labels(label_path):
    """YOLO 라벨 파일 → [(cls, xc, yc, w, h), ...]. 파일이 없으면 빈 리스트."""
    boxes = []
    if not label_path or not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                continue
            boxes.append((cls, xc, yc, w, h))
    return boxes


def _split_boxes_for_tile(boxes, W, H, x1, y1, x2, y2, min_visibility):
    """전체 이미지 기준 박스들을 특정 타일 좌표계로 클리핑 + 재정규화.

    x1,y1,x2,y2 : 타일의 픽셀 경계 (전체 이미지 기준, 이미지 슬라이싱과 동일)
    반환         : 해당 타일에 속하는 YOLO 라인 리스트

    ※ 타일 좌표를 인자로 받으므로 분할 개수(2x2/3x3/NxN)와 무관하게 동작.
    """
    tw = x2 - x1
    th = y2 - y1
    lines = []

    for cls, xc, yc, w, h in boxes:
        # 정규화 좌표 → 전체 이미지 픽셀 좌표
        bx1 = (xc - w / 2) * W
        bx2 = (xc + w / 2) * W
        by1 = (yc - h / 2) * H
        by2 = (yc + h / 2) * H

        # 타일과의 교집합
        ix1 = max(bx1, x1)
        iy1 = max(by1, y1)
        ix2 = min(bx2, x2)
        iy2 = min(by2, y2)

        iw = ix2 - ix1
        ih = iy2 - iy1
        if iw <= 0 or ih <= 0:
            continue  # 이 타일과 겹치지 않음

        # 원본 박스 대비 남은 면적 비율이 너무 작으면(자투리) 버림
        orig_area = (bx2 - bx1) * (by2 - by1)
        if orig_area > 0 and (iw * ih) / orig_area < min_visibility:
            continue

        # 타일 로컬 좌표계로 재정규화
        new_xc = ((ix1 + ix2) / 2 - x1) / tw
        new_yc = ((iy1 + iy2) / 2 - y1) / th
        new_w = iw / tw
        new_h = ih / th

        lines.append(f"{cls} {new_xc:.6f} {new_yc:.6f} {new_w:.6f} {new_h:.6f}")

    return lines


def _tiles_complete(dest_folder, label_dest_folder, base_name, grid):
    """이미지 grid×grid 타일 + 라벨 grid×grid 타일이 모두 존재하는지 확인."""
    for row in range(grid):
        for col in range(grid):
            img_p = os.path.join(dest_folder, f"{base_name}_{row}_{col}.jpg")
            lbl_p = os.path.join(label_dest_folder, f"{base_name}_{row}_{col}.txt")
            if not os.path.exists(img_p) or not os.path.exists(lbl_p):
                return False
    return True


def _resolve_label_path(img_path, source_folder, label_source_folder):
    """이미지에 대응하는 원본 라벨 경로를 여러 후보에서 탐색.

    1) 미러 구조 : labels/<device>/<name>.txt   (이미지와 동일한 하위폴더)
    2) 평면 구조 : labels/<name>.txt            (모든 txt가 한 폴더에)
    못 찾으면 None 반환.
    """
    base = os.path.splitext(os.path.basename(img_path))[0]
    rel = os.path.relpath(img_path, source_folder)
    rel_txt = os.path.splitext(rel)[0] + ".txt"
    candidates = [
        os.path.join(label_source_folder, rel_txt),
        os.path.join(label_source_folder, base + ".txt"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _process_image(img_path, label_path, dest_folder, label_dest_folder,
                   grid=3, gamma=0.5, min_visibility=0.1, overwrite=False):
    filename = os.path.basename(img_path)
    base_name = os.path.splitext(filename)[0]

    if not overwrite and _tiles_complete(dest_folder, label_dest_folder, base_name, grid):
        return "skipped"

    image = cv2.imread(img_path)
    if image is None:
        return "error"

    boxes = _read_yolo_labels(label_path)

    height, width, _ = image.shape
    tile_height = height // grid
    tile_width = width // grid

    for row in range(grid):
        for col in range(grid):
            y1 = row * tile_height
            # 마지막 행/열은 정수 나눗셈 나머지 픽셀까지 포함해 경계 손실 방지
            y2 = height if row == grid - 1 else (row + 1) * tile_height
            x1 = col * tile_width
            x2 = width if col == grid - 1 else (col + 1) * tile_width

            # --- 이미지 타일 ---
            tile = apply_gamma_correction(image[y1:y2, x1:x2], gamma)
            cv2.imwrite(os.path.join(dest_folder, f"{base_name}_{row}_{col}.jpg"), tile)

            # --- 라벨 타일 (객체 없으면 빈 파일 생성) ---
            lines = _split_boxes_for_tile(boxes, width, height, x1, y1, x2, y2, min_visibility)
            with open(os.path.join(label_dest_folder, f"{base_name}_{row}_{col}.txt"), "w") as f:
                if lines:
                    f.write("\n".join(lines) + "\n")

    return "done"


def split_image_into_grid(source_folder, dest_folder,
                          label_source_folder, label_dest_folder,
                          grid=3, workers=4, gamma=0.5, min_visibility=0.1,
                          overwrite=False):
    # 전체 작업 목록 수집
    tasks = []
    label_found = label_missing = 0
    missing_samples = []
    for folder in sorted(os.listdir(source_folder)):
        source = os.path.join(source_folder, folder)
        if not os.path.isdir(source):
            continue

        dest = os.path.join(dest_folder, folder)
        lbl_dst = os.path.join(label_dest_folder, folder)
        os.makedirs(dest, exist_ok=True)
        os.makedirs(lbl_dst, exist_ok=True)

        for filename in sorted(os.listdir(source)):
            if filename.lower().endswith(".jpg"):
                img_path = os.path.join(source, filename)
                label_path = _resolve_label_path(img_path, source_folder, label_source_folder)
                if label_path:
                    label_found += 1
                else:
                    label_missing += 1
                    if len(missing_samples) < 5:
                        missing_samples.append(img_path)
                tasks.append((img_path, label_path, dest, lbl_dst))

    total = len(tasks)
    done = skipped = errors = 0
    print(f"총 {total}개 이미지 (grid={grid}x{grid}={grid * grid}분할, workers={workers}, "
          f"gamma={gamma}, min_visibility={min_visibility}, overwrite={overwrite})")
    print(f"라벨 매칭: 발견 {label_found}개 / 누락 {label_missing}개")
    if label_missing:
        print("⚠️ 라벨을 찾지 못한 이미지 예시 (경로/구조 확인 필요):")
        for s in missing_samples:
            print(f"    - {s}")
    if label_found == 0:
        print("❌ 라벨을 하나도 찾지 못했습니다. label_source_folder 경로 또는 "
              "폴더/파일명 구조를 확인하세요. (모든 라벨이 빈 파일로 생성됩니다)")

    bar = tqdm(total=total, unit="img") if HAS_TQDM else None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_process_image, img, lbl, dst, lbl_dst,
                            grid, gamma, min_visibility, overwrite): img
            for img, lbl, dst, lbl_dst in tasks
        }
        for future in as_completed(futures):
            try:
                status = future.result()
            except Exception as e:
                print(f"⚠️ 오류: {futures[future]} — {e}")
                status = "error"

            if status == "done":
                done += 1
            elif status == "skipped":
                skipped += 1
            else:
                errors += 1

            if bar:
                bar.update(1)
                bar.set_postfix(done=done, skip=skipped, err=errors)
            else:
                processed = done + skipped + errors
                if processed % 50 == 0 or processed == total:
                    print(f"[{processed}/{total}] done={done}, skip={skipped}, err={errors}")

    if bar:
        bar.close()
    print(f"\n완료: {done}개 처리 / {skipped}개 스킵 / {errors}개 오류")


if __name__ == "__main__":
    source_folder = "/mnt/nas3_cts/data/"
    dest_folder = "/mnt/nas3_cts/gamma/gamma_3x3/"
    label_source_folder = "/mnt/nas3_cts/labels/"
    label_dest_folder = "/mnt/nas3_cts/gamma/labels_3x3/"

    split_image_into_grid(
        source_folder, dest_folder,
        label_source_folder, label_dest_folder,
        grid=3,  # 3 → 9분할(3x3). 2로 두면 기존 4분할과 동일.
        workers=4, gamma=0.5, min_visibility=0.1,
        # 이전 실행에서 빈 라벨/타일이 이미 만들어졌다면 True 로 재생성.
        # 정상화 후에는 False 로 두면 이어서 처리(스킵) 가능.
        overwrite=True,
    )