"""
학습된 모델로 test split 평가 + 지표 저장
- top1/top5 (Ultralytics)
- Precision / Recall / F1 (클래스별 + macro/weighted, sklearn)
- Confusion Matrix
실행: python /home/kevin/cts_koica/src/test.py
"""
from ultralytics import YOLO
import torch
import numpy as np
import json
import csv
from datetime import datetime
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score,
)

DATA_DIR = Path("/mnt/nas1/Datasets_modified/cts_koica/dataset")
MODEL_ROOT = Path("/mnt/nas1/Datasets_modified/cts_koica/model")
IMGSZ = 1024
BATCH = 16
RESULT_DIR = Path("/home/kevin/cts_koica/results")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_latest_weights():
    """가장 최근 학습 run의 best.pt 자동 탐색"""
    runs = sorted(
        [d for d in MODEL_ROOT.glob("yolo11s_cts_koica_1024_*")
         if (d / "weights/best.pt").exists()],
        key=lambda d: d.stat().st_mtime,
    )
    if not runs:
        raise FileNotFoundError(f"학습된 모델을 찾을 수 없습니다: {MODEL_ROOT}")
    return str(runs[-1] / "weights/best.pt")


def main():
    WEIGHTS = find_latest_weights()
    print(f"[사용 가중치] {WEIGHTS}")

    device = 0 if torch.cuda.is_available() else "cpu"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(WEIGHTS)
    names = model.names                       # {idx: classname}
    class_names = [names[i] for i in range(len(names))]
    name_to_idx = {v: k for k, v in names.items()}

    # ===== test 이미지 수집 (폴더명 = 정답 라벨) =====
    test_dir = DATA_DIR / "test"
    images, y_true = [], []
    for cls_dir in sorted(test_dir.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in name_to_idx:
            continue
        for p in cls_dir.iterdir():
            if p.suffix.lower() in IMG_EXTS:
                images.append(str(p))
                y_true.append(name_to_idx[cls_dir.name])

    print(f"[test 이미지] {len(images)}장")

    # ===== 추론 (배치 단위) =====
    y_pred = []
    for i in range(0, len(images), BATCH):
        batch = images[i:i + BATCH]
        results = model.predict(batch, imgsz=IMGSZ, device=device, verbose=False)
        for r in results:
            y_pred.append(int(r.probs.top1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    labels = list(range(len(class_names)))

    # ===== 지표 계산 =====
    overall_acc = accuracy_score(y_true, y_pred)

    # 클래스별
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    # macro / weighted 평균
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)   # 행=실제, 열=예측

    # ===== 콘솔 출력 =====
    print(f"\n[전체] accuracy = {overall_acc:.4f}")
    print(f"[macro]    P={p_macro:.4f}  R={r_macro:.4f}  F1={f1_macro:.4f}")
    print(f"[weighted] P={p_wt:.4f}  R={r_wt:.4f}  F1={f1_wt:.4f}")
    print("\n[클래스별 지표]")
    print(f"  {'class':<16}{'precision':>11}{'recall':>9}{'f1':>9}{'support':>9}")
    for i, cls in enumerate(class_names):
        print(f"  {cls:<16}{p[i]:>11.4f}{r[i]:>9.4f}{f1[i]:>9.4f}{int(support[i]):>9}")

    print("\n[Confusion Matrix]  행=실제 / 열=예측")
    print(" " * 16 + "".join(f"{c[:10]:>12}" for c in class_names))
    for i, cls in enumerate(class_names):
        print(f"{cls:<16}" + "".join(f"{cm[i, j]:>12}" for j in range(len(class_names))))

    # ===== 저장: JSON =====
    per_class = {
        cls: {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, cls in enumerate(class_names)
    }
    result = {
        "timestamp": stamp,
        "weights": WEIGHTS,
        "n_test": len(images),
        "overall_accuracy": round(float(overall_acc), 4),
        "macro_avg": {"precision": round(float(p_macro), 4),
                      "recall": round(float(r_macro), 4),
                      "f1": round(float(f1_macro), 4)},
        "weighted_avg": {"precision": round(float(p_wt), 4),
                         "recall": round(float(r_wt), 4),
                         "f1": round(float(f1_wt), 4)},
        "per_class": per_class,
        "confusion_matrix": {"labels": class_names,
                             "matrix": cm.astype(int).tolist(),
                             "axis": "row=true, col=pred"},
    }
    json_path = RESULT_DIR / f"test_metrics_{stamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ===== 저장: CSV =====
    csv_path = RESULT_DIR / f"test_metrics_{stamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for i, cls in enumerate(class_names):
            w.writerow([cls, round(float(p[i]), 4), round(float(r[i]), 4),
                        round(float(f1[i]), 4), int(support[i])])
        w.writerow([])
        w.writerow(["macro_avg", round(float(p_macro), 4), round(float(r_macro), 4), round(float(f1_macro), 4), ""])
        w.writerow(["weighted_avg", round(float(p_wt), 4), round(float(r_wt), 4), round(float(f1_wt), 4), ""])
        w.writerow(["accuracy", "", "", round(float(overall_acc), 4), len(images)])

    # ===== 저장: TXT (sklearn 표준 리포트) =====
    txt_path = RESULT_DIR / f"test_report_{stamp}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"CTS KOICA - Test 평가 리포트\n실행: {stamp}\n가중치: {WEIGHTS}\n")
        f.write("=" * 60 + "\n")
        f.write(classification_report(y_true, y_pred, labels=labels,
                                      target_names=class_names, zero_division=0, digits=4))
        f.write("\n[Confusion Matrix]  행=실제 / 열=예측\n")
        f.write(" " * 16 + "".join(f"{c[:10]:>12}" for c in class_names) + "\n")
        for i, cls in enumerate(class_names):
            f.write(f"{cls:<16}" + "".join(f"{cm[i, j]:>12}" for j in range(len(class_names))) + "\n")

    print(f"\n[지표 저장]")
    print(f"  JSON: {json_path}")
    print(f"  CSV : {csv_path}")
    print(f"  TXT : {txt_path}")


if __name__ == "__main__":
    main()