"""Bước 2 – Layout detection bằng YOLO (Ultralytics): ảnh trang -> các vùng theo mục CV."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import area, ioa
from .schema import Region

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for config.py
from config import merge_label  # noqa: E402  13-class weights -> 9 classes, one table for the project


class LayoutDetector:
    def __init__(self, weights, device: str | None = None, imgsz: int = 1024):
        from ultralytics import YOLO  # import trễ để các module khác dùng được khi chưa cài

        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.device = device
        self.imgsz = imgsz
        self.names = self.model.names  # {id: name}

    def detect(self, image: np.ndarray, conf: float = 0.25, iou: float = 0.5,
               page_index: int = 0, min_area_frac: float = 1e-4) -> list[Region]:
        return self.detect_many([image], conf, iou, [page_index], min_area_frac)[0]

    def detect_many(self, images: list[np.ndarray], conf: float = 0.25, iou: float = 0.5,
                    page_indices: list[int] | None = None, min_area_frac: float = 1e-4) -> list[list[Region]]:
        """All pages of one CV in a single predict call (one batch)."""
        if not images:
            return []
        results = self.model.predict(
            [Image.fromarray(im) for im in images],  # PIL -> tránh nhầm RGB/BGR
            conf=conf, iou=iou, imgsz=self.imgsz, device=self.device,
            agnostic_nms=True,        # 1 vùng chỉ nên có 1 nhãn mục
            verbose=False,
        )
        pages = page_indices or list(range(len(images)))
        return [self._regions(res, im, p, min_area_frac) for res, im, p in zip(results, images, pages, strict=True)]

    def _regions(self, res, image: np.ndarray, page_index: int, min_area_frac: float) -> list[Region]:
        h, w = image.shape[:2]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy = res.boxes.xyxy.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        scores = res.boxes.conf.cpu().numpy()

        regions = []
        for b, c, s in zip(xyxy, cls, scores, strict=True):
            box = tuple(float(v) for v in b)
            if area(box) < min_area_frac * w * h:
                continue
            label = merge_label(str(self.names[int(c)]))
            regions.append(Region(page=page_index, label=label, bbox=box, score=float(s)))
        return remove_contained(regions)


def remove_contained(regions: list[Region], thr: float = 0.85) -> list[Region]:
    """Bỏ box cùng nhãn nằm gần trọn trong box khác (YOLO đôi khi ra box con trùng mục).
    Box khác nhãn lồng nhau (vd JOB_TITLE trong PROFILE) được giữ lại."""
    keep = []
    for i, r in enumerate(regions):
        dominated = any(
            j != i and o.label == r.label and area(o.bbox) >= area(r.bbox)
            and ioa(r.bbox, o.bbox) >= thr and (area(o.bbox) > area(r.bbox) or j < i)
            for j, o in enumerate(regions)
        )
        if not dominated:
            keep.append(r)
    return keep
