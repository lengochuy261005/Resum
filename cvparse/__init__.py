"""cvparse – pipeline phân tích bố cục CV: chuẩn hoá -> YOLO layout -> text layer/OCR -> hậu xử lý."""
from .schema import Word, Line, Page, Region, Section

__all__ = ["Word", "Line", "Page", "Region", "Section",
           "CVLayoutPipeline", "PipelineConfig", "PipelineResult"]


def __getattr__(name: str):
    # Lazy: the pipeline pulls in PyMuPDF/ultralytics; light submodules (regex_fields, structure)
    # stay importable in environments without them, e.g. the Label Studio ML backend venv.
    if name in ("CVLayoutPipeline", "PipelineConfig", "PipelineResult"):
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)
