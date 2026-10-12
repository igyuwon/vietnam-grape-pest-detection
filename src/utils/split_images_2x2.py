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


def _tiles_complete(dest_folder, base_name):
    """저장 대상 4개 타일이 모두 존재하는지 확인."""
    for row in range(2):
        for col in range(2):
            if not os.path.exists(os.path.join(dest_folder, f"{base_name}_{row}_{col}.jpg")):
                return False
    return True


def _process_image(img_path, dest_folder):
    filename = os.path.basename(img_path)
    base_name = os.path.splitext(filename)[0]

    if _tiles_complete(dest_folder, base_name):
        return "skipped"

    image = cv2.imread(img_path)
    if image is None:
        return "error"

    height, width, _ = image.shape
    tile_height = height // 2
    tile_width = width // 2

    for row in range(2):
        for col in range(2):
            y1 = row * tile_height
            y2 = height if row == 1 else (row + 1) * tile_height
            x1 = col * tile_width
            x2 = width if col == 1 else (col + 1) * tile_width

            tile = apply_gamma_correction(image[y1:y2, x1:x2], 0.6)
            cv2.imwrite(os.path.join(dest_folder, f"{base_name}_{row}_{col}.jpg"), tile)

    return "done"


def split_image_into_2x2(source_folder, dest_folder, workers=4):
    # 전체 작업 목록 수집
    tasks = []
    for folder in sorted(os.listdir(source_folder)):
        source = os.path.join(source_folder, folder)
        if not os.path.isdir(source):
            continue
        dest = os.path.join(dest_folder, folder)
        os.makedirs(dest, exist_ok=True)
        for filename in sorted(os.listdir(source)):
            if filename.lower().endswith(".jpg"):
                tasks.append((os.path.join(source, filename), dest))

    total = len(tasks)
    done = skipped = errors = 0
    print(f"총 {total}개 이미지 (workers={workers})")

    bar = tqdm(total=total, unit="img") if HAS_TQDM else None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_image, img, dst): img for img, dst in tasks}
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
    source_folder = "/mnt/nas3_cts/images/"
    dest_folder = "/mnt/nas3_cts/gamma_2x2/"
    split_image_into_2x2(source_folder, dest_folder, workers=4)