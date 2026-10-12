import cv2
import numpy as np
import os
from pathlib import Path

def apply_gamma_correction(image, gamma=0.5):
    table = np.array([
        ((i / 255.0) ** gamma) * 255 for i in range(256)
    ]).astype("uint8")
    return cv2.LUT(image, table)

if __name__ == "__main__":
    # 설정
    input_folders = "/mnt/nas3_cts/images/"
    output_folders = "/mnt/nas3_cts/gamma"
    gamma = 0.5

    os.makedirs(output_folders, exist_ok=True)

    # 이미지 처리
    for folder_name in os.listdir(input_folders):
        input_folder = os.path.join(input_folders, folder_name)
        output_folder = os.path.join(output_folders, folder_name)

        # 폴더가 아닌 항목은 건너뜀
        if not os.path.isdir(input_folder):
            continue

        # 폴더가 이미 있어도 건너뛰지 않고, 이미지 단위로 판단
        os.makedirs(output_folder, exist_ok=True)

        for img_file in os.listdir(input_folder):
            if not img_file.endswith(".jpg"):
                continue

            out_path = os.path.join(output_folder, img_file)
            # 이미 gamma 처리된 이미지는 건너뜀
            if os.path.exists(out_path):
                continue

            img_path = os.path.join(input_folder, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            gamma_corrected = apply_gamma_correction(img, gamma)
            cv2.imwrite(out_path, gamma_corrected)