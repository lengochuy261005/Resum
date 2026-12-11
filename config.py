"""
Cấu hình dùng chung cho toàn bộ pipeline CV layout.

Mọi script import từ đây, nên chỉ cần sửa đường dẫn / class ở MỘT chỗ.
Thư mục gốc mặc định là thư mục chứa file này (D:\\Final, E:\\Final... đều chạy không cần cấu hình);
vẫn có thể ép bằng biến môi trường:  set CV_BASE_DIR=E:\\Other
"""

import os
from pathlib import Path

# ============================================================
# ĐƯỜNG DẪN
# ============================================================

BASE_DIR = Path(os.environ.get("CV_BASE_DIR") or Path(__file__).resolve().parent)

PDF_DIR = BASE_DIR / "data" / "raw" / "cv"                 # PDF gốc
PNG_DIR = BASE_DIR / "PNG"                # ảnh render từ PDF
RAW_DATASET_DIR = BASE_DIR / "data" / "processed" / "yolo" / "v1"         # original 13-class dataset (read-only)
DATASET_DIR = BASE_DIR / "data" / "processed" / "yolo" / "v5"          # 9 classes, 1153 CVs (ProjectGop.json, 2026-12-10)
RUNS_DIR = BASE_DIR / "experiments"              # output training
RUN_NAME = "v5_yolo11s_coco"       # training run that produced BEST_WEIGHTS
# 9 classes, v5 test mAP50-95 0.724 vs 0.412 for v3 (outputs/layout_experiments/2026-12-10/summary.md).
# Previous defaults: models/v3/yolo11s_coco.pt (2026-10-31), models/layout_yolo_v2.pt (13 classes, 2026-10-22).
BEST_WEIGHTS = BASE_DIR / "models" / "v5" / "yolo11s_coco.pt"

WEIGHTS_DIR = BASE_DIR / "models"        # scratch.pt / finetune.pt (training/train.py copy vào đây)
SCRATCH_WEIGHTS = WEIGHTS_DIR / "scratch.pt"
FINETUNE_WEIGHTS = WEIGHTS_DIR / "finetune.pt"
PRETRAINED_DIR = WEIGHTS_DIR / "pretrained"  # yolo11s.pt, yolo26n.pt ... (COCO checkpoints for finetune)
NER_WEIGHTS = WEIGHTS_DIR / "ner.pt"          # labelstudio/auto_retrain.py --kind ner ghi vào đây
LS_DIR = BASE_DIR / "labelstudio"         # export, tasks pre-annotate, label config
LS_ROUNDS_DIR = BASE_DIR / "data" / "interim" / "ls_rounds"    # dữ liệu từng vòng retrain

# ============================================================
# LABEL STUDIO
# ============================================================

LS_PORT = 8080
ML_BACKEND_PORT = 9090
LS_URL = f"http://localhost:{LS_PORT}"
# Local storage của project trỏ vào PNG_DIR, document root = BASE_DIR
# -> URL ảnh: /data/local-files/?d=PNG/CV_1_page_001.png
PAGE_NAME = "{stem}_page_{page:03d}.png"   # tên ảnh trang khi render PDF

# ============================================================
# THAM SỐ ẢNH / MODEL
# ============================================================

RENDER_DPI = 300   # 300 DPI → trang A4 = 2482 × 3510 (đúng với dữ liệu gán nhãn)
IMGSZ = 1024       # PHẢI giống nhau giữa train / predict / demo

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ============================================================
# CLASS
# ============================================================

# 13 labels of the original annotation (Label Studio, data/processed/yolo/v1/labels, models/layout_yolo_v2.pt)
RAW_CLASS_NAMES = [
    "NAME", "CONTACT", "SUMMARY", "EDUCATION", "EXPERIENCE", "SKILLS",
    "CERTIFICATION", "PROJECT", "ACHIEVEMENT", "LANGUAGE", "REFERENCE", "OTHER",
    "JOB_TITLE",  # appended last so ids 0-11 of older weights stay unchanged
]
# Certificates and foreign languages are listed under education in most Vietnamese CVs -> one class
LABEL_MERGE = {"CERTIFICATION": "EDUCATION", "LANGUAGE": "EDUCATION", "PROJECT": "EXPERIENCE",
               "REFERENCE": "OTHER"}  # REFERENCE dropped from the label set in the 2026-10 relabel
CLASS_NAMES = [c for c in RAW_CLASS_NAMES if c not in LABEL_MERGE]  # 9 classes (= labelstudio/label_config_10.xml without REFERENCE)
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def merge_label(name: str) -> str:
    """Raw / old-weights label -> merged label ('LANGUAGE' -> 'EDUCATION')."""
    return LABEL_MERGE.get(name, name)


def class_name(class_id: int) -> str:
    return CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else f"CLASS_{class_id}"


def natural_key(path) -> list:
    """Sắp xếp tự nhiên: CV_2 < CV_10 < CV_100 (thay vì CV_10 < CV_100 < CV_2)."""
    import re

    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(path))]


def cv_group(stem: str) -> str:
    """'CV_102_page_002' → 'cv_102'. Dùng để gom các trang của cùng một CV."""
    import re

    m = re.match(r"(?i)^(cv[_ -]?\d+)", stem)
    if m:
        return m.group(1).lower().replace(" ", "_").replace("-", "_")
    m = re.match(r"(?i)^(.*?)[_ -](?:page|p)[_ -]?\d+$", stem)
    return (m.group(1) if m else stem).lower()


def page_number(stem: str) -> int:
    """'CV_102_page_002' → 2 (không có số trang → 1)."""
    import re

    m = re.search(r"(?i)(?:page|p)[_ -]?(\d+)$", stem)
    return int(m.group(1)) if m else 1


def active_weights() -> Path:
    """Trọng số ML backend / demo dùng: env YOLO_WEIGHTS > models/finetune.pt > BEST_WEIGHTS.
    Gọi lại mỗi request -> khi retrain tạo finetune.pt, backend tự chuyển sang."""
    env = os.environ.get("YOLO_WEIGHTS")
    if env:
        return Path(env)
    return FINETUNE_WEIGHTS if FINETUNE_WEIGHTS.exists() else BEST_WEIGHTS


def pretrained_weights(arch: str) -> str:
    """'yolo11s' -> path in PRETRAINED_DIR if present, else 'yolo11s.pt' (Ultralytics downloads it)."""
    local = PRETRAINED_DIR / f"{arch}.pt"
    return str(local) if local.exists() else f"{arch}.pt"


def auto_device() -> str:
    """'0' nếu có CUDA, ngược lại 'cpu' (tránh crash khi máy không có GPU)."""
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
