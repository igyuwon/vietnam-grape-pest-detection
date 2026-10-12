import os
import re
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

_FILENAME_DATE_RE = re.compile(r"(\d{8})T")


def _parse_date_from_filename(filename):
    """capture_20260621T013406728Z.jpg 형식의 파일명에서 YYYYMMDD 날짜를 추출."""
    match = _FILENAME_DATE_RE.search(filename)
    return match.group(1) if match else None


def _halves_complete(dest_folder, base_name):
    """이미지 상/하단 절반 타일이 모두 존재하는지 확인."""
    for half in range(2):
        img_p = os.path.join(dest_folder, f"{base_name}_{half}.jpg")
        if not os.path.exists(img_p):
            return False
    return True


def _process_image(img_path, dest_folder, target_size, gamma=0.5, overwrite=False):
    filename = os.path.basename(img_path)
    base_name = os.path.splitext(filename)[0]

    if not overwrite and _halves_complete(dest_folder, base_name):
        return "skipped"

    image = cv2.imread(img_path)
    if image is None:
        return "error"

    target_w, target_h = target_size
    if image.shape[1] != target_w or image.shape[0] != target_h:
        image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)

    half_h = target_h // 2

    for half in range(2):
        y1 = half * half_h
        # 마지막 절반은 정수 나눗셈 나머지 픽셀까지 포함해 경계 손실 방지
        y2 = target_h if half == 1 else half_h

        tile = apply_gamma_correction(image[y1:y2, :], gamma)
        cv2.imwrite(os.path.join(dest_folder, f"{base_name}_{half}.jpg"), tile)

    return "done"


def split_image_in_half(source_folder, dest_folder,
                        target_size=(3264, 2448), workers=4, gamma=0.5,
                        overwrite=False):
    # 디바이스별 폴더 구조는 그대로 유지하되, 그 안에서 파일명(capture_YYYYMMDDTHHMMSSmmmZ)의
    # 날짜를 파싱해 dest_folder/디바이스/날짜/ 로 분류한다. 라벨은 전혀 읽거나 쓰지 않는다.
    tasks = []
    created_dirs = set()
    unparsed = 0
    for folder in sorted(os.listdir(source_folder)):
        source = os.path.join(source_folder, folder)
        if not os.path.isdir(source):
            continue

        for filename in sorted(os.listdir(source)):
            if not filename.lower().endswith(".jpg"):
                continue

            date_str = _parse_date_from_filename(filename)
            if date_str is None:
                unparsed += 1
                continue

            dest = os.path.join(dest_folder, folder, date_str)
            if dest not in created_dirs:
                os.makedirs(dest, exist_ok=True)
                created_dirs.add(dest)

            img_path = os.path.join(source, filename)
            tasks.append((img_path, dest))

    total = len(tasks)
    done = skipped = errors = 0
    print(f"총 {total}개 이미지 (target_size={target_size[0]}x{target_size[1]}, "
          f"상/하 절반 분할, workers={workers}, gamma={gamma}, overwrite={overwrite})")
    if unparsed:
        print(f"⚠️ 날짜 파싱 실패로 제외된 파일: {unparsed}개")

    bar = tqdm(total=total, unit="img") if HAS_TQDM else None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_process_image, img, dst, target_size, gamma, overwrite): img
            for img, dst in tasks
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
    source_folder = "/mnt/nas3_cts/images/"
    dest_folder = "/mnt/nas3_cts/resize/images/"

    split_image_in_half(
        source_folder, dest_folder,
        target_size=(3264, 2448),  # 두 해상도(3264x2448, 4080x3060)를 이 크기로 통일
        workers=4, gamma=0.5,
        # 이미 두 타일(_0, _1)이 모두 존재하는 이미지는 건너뛰고 신규 이미지만 처리.
        # 강제 재생성이 필요하면 True.
        overwrite=False,
    )
