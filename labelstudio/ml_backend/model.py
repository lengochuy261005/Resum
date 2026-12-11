"""Label Studio ML backend (v2) cho YOLO layout CV và NER, cùng một URL.

Label Studio gọi /predict khi annotator mở task (hoặc khi bấm "Retrieve Predictions"),
backend trả về gợi ý; annotator chỉ cần sửa thay vì vẽ từ đầu.
- Project có <RectangleLabels> -> YOLO box (Multi-page valueList có item_index, hoặc ảnh đơn).
- Project NER (<Labels> trên <Text>, ner/label_config.xml) -> vùng section + thực thể NER.
Mỗi RETRAIN_EVERY task được submit, fit() chạy labelstudio/auto_retrain.py ở nền; khi xong,
trọng số mới được nạp ở request kế tiếp (học lại từ nhãn người sửa).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from label_studio_ml.model import LabelStudioMLBase  # noqa: E402
from label_studio_ml.response import ModelResponse  # noqa: E402

from config import BASE_DIR, IMGSZ, LS_ROUNDS_DIR, NER_WEIGHTS, active_weights, auto_device  # noqa: E402
from labelstudio.core import (CACHE, detect, open_rgb, parse_label_config,  # noqa: E402
                              resolve_local, task_score, to_ls_results)

log = logging.getLogger(__name__)

# Mặc định lấy từ config.py; env chỉ để ghi đè khi cần.
# Trọng số được chọn lại MỖI request (config.active_weights): YOLO_WEIGHTS > finetune.pt > BEST_WEIGHTS
CONF = float(os.getenv("YOLO_CONF", "0.25"))
IOU = float(os.getenv("YOLO_IOU", "0.5"))
IMGSZ = int(os.getenv("YOLO_IMGSZ", str(IMGSZ)))
DEVICE = os.getenv("YOLO_DEVICE") or auto_device()
DOC_ROOT = os.getenv("LOCAL_FILES_DOCUMENT_ROOT", str(BASE_DIR))  # = document root của Label Studio
LABEL_MAP = json.loads(os.getenv("LABEL_MAP", "{}"))      # {"ten_lop_yolo": "ten_label_LS"}
RETRAIN_EVERY = int(os.getenv("RETRAIN_EVERY", "20"))     # 0 = tắt tự retrain
TRAIN_PYTHON = os.getenv("TRAIN_PYTHON", sys.executable)  # Python có GPU torch để train
_TRAINING: dict[str, subprocess.Popen] = {}              # project -> job đang chạy (backend 1 process)


class CVLayoutBackend(LabelStudioMLBase):

    def setup(self):
        w = str(NER_WEIGHTS if not self._is_yolo() else active_weights())
        if Path(w).exists():
            self.set("model_version", CACHE.version(w))

    def _is_yolo(self) -> bool:
        return "<RectangleLabels" in (self.label_config or "")

    def _image_path(self, url: str, task_id) -> str:
        p = resolve_local(url, DOC_ROOT)          # nhanh: đọc thẳng từ ổ đĩa
        if p is not None:
            return str(p)
        return self.get_local_path(url, task_id=task_id)  # fallback: tải qua API Label Studio

    def predict(self, tasks, context=None, **kwargs) -> ModelResponse:
        if not self._is_yolo():
            return self._predict_ner(tasks)
        cfg = parse_label_config(self.label_config)
        weights = str(active_weights())
        model = CACHE.get(weights)
        version = CACHE.version(weights)

        missing = sorted({str(n) for n in model.names.values()} - set(LABEL_MAP) - set(cfg.labels))
        if missing:
            log.warning("Lớp YOLO không có trong label config (sẽ bị bỏ): %s", missing)

        predictions = []
        for task in tasks:
            urls = task["data"].get(cfg.value_key)
            urls = urls if isinstance(urls, list) else [urls]
            results, scores = [], []
            for k, url in enumerate(urls):
                try:
                    img = open_rgb(self._image_path(url, task.get("id")))
                except Exception as e:  # noqa: BLE001
                    log.error("Task %s trang %s: không đọc được ảnh %s (%s)", task.get("id"), k, url, e)
                    continue
                dets = detect(model, img, CONF, IOU, IMGSZ, DEVICE)
                r, s = to_ls_results(dets, img.width, img.height, cfg,
                                     item_index=k if cfg.multipage else None, label_map=LABEL_MAP)
                results += r
                scores += s
            predictions.append({"result": results, "score": task_score(scores), "model_version": version})
        return ModelResponse(predictions=predictions, model_version=version)

    def _predict_ner(self, tasks) -> ModelResponse:
        """Section regions from data.sections (pdf_layout) + NER spans once models/ner.pt exists."""
        model = None
        if NER_WEIGHTS.exists():
            from ner.predict import CACHE as NER_CACHE  # transformers only needed for NER projects
            model = NER_CACHE.get(NER_WEIGHTS, DEVICE)
        weak = None
        if model is None:  # no trained NER yet: keyword pre-labels (ner/weak_rules.yaml) instead of nothing
            from ner.weak_label import MODEL_VERSION, WeakLabeler
            weak = WeakLabeler()
        version = CACHE.version(str(NER_WEIGHTS)) if model else MODEL_VERSION

        def region(name, s, e, lab, text):
            return {"from_name": name, "to_name": "text", "type": "labels",
                    "value": {"start": s, "end": e, "text": text[s:e], "labels": [lab]}}

        predictions = []
        for task in tasks:
            text, secs = task["data"]["text"], task["data"].get("sections") or []
            secs = secs or [(0, len(text), task["data"].get("section", "OTHER"))]
            result = [region("section", s, e, lab, text) for s, e, lab in secs]
            if model:
                result += [region("label", s, e, lab, text) for s, e, lab in model.predict(text, secs)]
            else:
                result += [region("label", s, e, lab, text) for s, e, lab in weak.label(text, secs)]
            predictions.append({"result": result, "model_version": version})
        # ponytail: no task score for NER (CRF gives no confidence); add marginals if
        # "sort by prediction score" is needed for NER too.
        return ModelResponse(predictions=predictions, model_version=version)

    def fit(self, event, data, **kwargs):
        """Webhook on each submit/update. Training is far too slow for the webhook itself, so every
        RETRAIN_EVERY submitted tasks start labelstudio/auto_retrain.py in the background."""
        if RETRAIN_EVERY <= 0 or event not in ("ANNOTATION_CREATED", "ANNOTATION_UPDATED", "START_TRAINING"):
            return
        project = str((data.get("project") or {}).get("id") or data.get("project_id") or self.project_id)
        n = int(self.get("new_since_train") or 0) + (event != "START_TRAINING")
        job = _TRAINING.get(project)
        if job is not None and job.poll() is None:
            self.set("new_since_train", str(n))
            log.info("Project %s: đang train, ghi nhận %d task mới cho vòng sau", project, n)
            return
        if n < RETRAIN_EVERY and event != "START_TRAINING":
            self.set("new_since_train", str(n))
            log.info("Project %s: %d/%d task mới trước khi retrain", project, n, RETRAIN_EVERY)
            return
        kind = "yolo" if self._is_yolo() else "ner"
        logf = LS_ROUNDS_DIR / f"auto_retrain_{kind}_p{project}.log"
        logf.parent.mkdir(parents=True, exist_ok=True)
        with open(logf, "a", encoding="utf-8") as fh:
            _TRAINING[project] = subprocess.Popen(
                [TRAIN_PYTHON, str(ROOT / "labelstudio" / "auto_retrain.py"), "--project", project, "--kind", kind],
                cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.set("new_since_train", "0")
        log.info("Project %s: bắt đầu retrain %s (%d task mới), log: %s", project, kind, n, logf)
