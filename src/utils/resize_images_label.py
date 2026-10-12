import os
import re
import shutil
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


def _split_label_line(x_center, y_center, w, h, split_ratio, half, min_overlap):
    """YOLO 정규화 좌표를 상(half=0)/하(half=1) 타일 기준으로 재계산.

    분할 경계에 걸친 박스는 해당 타일 영역으로 클리핑하며, 원본 높이 대비
    겹치는 비율이 min_overlap 미만이면 해당 타일에서는 제외한다.
    """
    y1 = y_center - h / 2
    y2 = y_center + h / 2

    if half == 0:
        ny1, ny2, span, offset = max(y1, 0.0), min(y2, split_ratio), split_ratio, 0.0
    else:
        ny1, ny2, span, offset = max(y1, split_ratio), min(y2, 1.0), 1.0 - split_ratio, split_ratio

    inter_h = ny2 - ny1
    if inter_h <= 0 or (h > 0 and inter_h / h < min_overlap):
        return None

    new_h = inter_h / span
    new_yc = ((ny1 + ny2) / 2 - offset) / span
    return x_center, new_yc, w, new_h


def _process_label(label_path, dest_folder, base_name, target_h, half_h,
                    overwrite=False, min_overlap=0.1):
    dst_paths = [os.path.join(dest_folder, f"{base_name}_{half}.txt") for half in range(2)]

    if not overwrite and all(os.path.exists(p) for p in dst_paths):
        return "skipped"

    if not os.path.exists(label_path):
        return "missing"

    split_ratio = half_h / target_h
    half_lines = {0: [], 1: []}

    with open(label_path, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id = parts[0]
            x_center, y_center, w, h = (float(v) for v in parts[1:])

            for half in range(2):
                result = _split_label_line(x_center, y_center, w, h, split_ratio, half, min_overlap)
                if result is not None:
                    nx, ny, nw, nh = result
                    half_lines[half].append(f"{cls_id} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")

    for half in range(2):
        with open(dst_paths[half], "w") as f:
            if half_lines[half]:
                f.write("\n".join(half_lines[half]) + "\n")

    return "done"


def split_labels_in_half(image_source_folder, label_source_folder, label_dest_folder,
                          target_size=(3264, 2448), workers=4,
                          overwrite=False, min_overlap=0.1):
    """image_source_folder의 폴더 구조를 그대로 따라가며, 같은 파일명(base_name)의
    라벨(label_source_folder, 평면 구조)을 찾아 상/하로 분할해 저장한다."""
    target_h = target_size[1]
    half_h = target_h // 2

    tasks = []
    for folder in sorted(os.listdir(image_source_folder)):
        source = os.path.join(image_source_folder, folder)
        if not os.path.isdir(source):
            continue

        dest = os.path.join(label_dest_folder, folder)
        os.makedirs(dest, exist_ok=True)

        for filename in sorted(os.listdir(source)):
            if filename.lower().endswith(".jpg"):
                base_name = os.path.splitext(filename)[0]
                label_path = os.path.join(label_source_folder, f"{base_name}.txt")
                tasks.append((label_path, dest, base_name))

    total = len(tasks)
    done = skipped = missing = 0
    print(f"총 {total}개 라벨 대상 (target_h={target_h}, 상/하 절반 분할, "
          f"workers={workers}, min_overlap={min_overlap}, overwrite={overwrite})")

    bar = tqdm(total=total, unit="lbl") if HAS_TQDM else None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_process_label, label_path, dest, base_name,
                             target_h, half_h, overwrite, min_overlap): label_path
            for label_path, dest, base_name in tasks
        }
        for future in as_completed(futures):
            try:
                status = future.result()
            except Exception as e:
                print(f"⚠️ 오류: {futures[future]} — {e}")
                status = "missing"

            if status == "done":
                done += 1
            elif status == "skipped":
                skipped += 1
            else:
                missing += 1

            if bar:
                bar.update(1)
                bar.set_postfix(done=done, skip=skipped, miss=missing)
            else:
                processed = done + skipped + missing
                if processed % 50 == 0 or processed == total:
                    print(f"[{processed}/{total}] done={done}, skip={skipped}, miss={missing}")

    if bar:
        bar.close()
    print(f"\n완료: {done}개 처리 / {skipped}개 스킵 / {missing}개 라벨 없음")


def split_image_in_half(source_folder, dest_folder,
                        target_size=(3264, 2448), workers=4, gamma=0.5,
                        overwrite=False):
    # 디바이스별 폴더 구조는 그대로 유지하되, 그 안에서 파일명(capture_YYYYMMDDTHHMMSSmmmZ)의
    # 날짜를 파싱해 dest_folder/디바이스/날짜/ 로 분류한다.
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


_SPLIT_SUFFIX_RE = re.compile(r"_[01]$")


def reorganize_existing_by_date(image_source_folder, root_folder, remove_empty_dirs=True):
    """image_source_folder(디바이스별 원본)를 참고해 root_folder에 이미 처리되어 있는
    결과 파일을 root_folder/디바이스/날짜(YYYYMMDD)/ 구조로 재배치한다. root_folder가
    디바이스 폴더 구조든, 예전에 잘못 평탄화된 날짜 폴더 구조든 상관없이 동작하며,
    이미 올바른 위치에 있는 파일은 건너뛰어 재실행해도 안전하다."""
    base_to_device = {}
    for device in sorted(os.listdir(image_source_folder)):
        device_source = os.path.join(image_source_folder, device)
        if not os.path.isdir(device_source):
            continue
        for filename in os.listdir(device_source):
            if filename.lower().endswith(".jpg"):
                base_to_device[os.path.splitext(filename)[0]] = device

    moved = skipped = conflicts = 0

    for entry in sorted(os.listdir(root_folder)):
        entry_path = os.path.join(root_folder, entry)
        if not os.path.isdir(entry_path):
            continue

        for filename in sorted(os.listdir(entry_path)):
            src_path = os.path.join(entry_path, filename)
            if not os.path.isfile(src_path):
                continue

            date_str = _parse_date_from_filename(filename)
            if date_str is None:
                skipped += 1
                print(f"⚠️ 날짜 파싱 실패로 건너뜀: {src_path}")
                continue

            base_name = _SPLIT_SUFFIX_RE.sub("", os.path.splitext(filename)[0])
            device = base_to_device.get(base_name)
            if device is None:
                skipped += 1
                print(f"⚠️ 원본에서 디바이스를 찾을 수 없어 건너뜀: {src_path}")
                continue

            dest_dir = os.path.join(root_folder, device, date_str)
            dst_path = os.path.join(dest_dir, filename)

            if src_path == dst_path:
                continue

            if os.path.exists(dst_path):
                conflicts += 1
                print(f"⚠️ 충돌(이미 존재): {dst_path} — 건너뜀 ({src_path})")
                continue

            os.makedirs(dest_dir, exist_ok=True)
            shutil.move(src_path, dst_path)
            moved += 1

        if remove_empty_dirs and os.path.isdir(entry_path) and not os.listdir(entry_path):
            os.rmdir(entry_path)

    print(f"재구성 완료: {moved}개 이동 / {skipped}개 날짜 파싱 실패 / {conflicts}개 충돌")


if __name__ == "__main__":
    source_folder = "/mnt/nas3_cts/images/"
    dest_folder = "/mnt/nas3_cts/resize/images/"
    label_source_folder = "/mnt/nas3_cts/labels/"
    label_dest_folder = "/mnt/nas3_cts/resize/labels/"

    split_image_in_half(
        source_folder, dest_folder,
        target_size=(3264, 2448),  # 두 해상도(3264x2448, 4080x3060)를 이 크기로 통일
        workers=4, gamma=0.5,
        # 이미 생성된 이미지는 건너뛰고 신규 이미지만 처리. 강제 재생성이 필요하면 True.
        overwrite=False,
    )

    split_labels_in_half(
        source_folder, label_source_folder, label_dest_folder,
        target_size=(3264, 2448),
        workers=4,
        overwrite=False,
        # 분할 경계에 걸친 박스는 원본 높이 대비 겹치는 비율이 이 값 미만이면 제외
        min_overlap=0.1,
    )
