"""Self-check for image-only inputs: a PDF that is just page photos and a DOCX that only holds
pictures must go to YOLO + OCR instead of returning no sections. Builds both from one rendered
CV page into outputs/tests/image_only_test/ and runs the pipeline on them.

    python scripts/check_image_only.py [--cv CV/<file>.pdf] [--weights models/layout_yolo_v2.pt]
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import BEST_WEIGHTS, PDF_DIR  # noqa: E402
from cvparse.pipeline import CVLayoutPipeline  # noqa: E402

OUT = ROOT / "outputs" / "tests" / "image_only_test"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def page_png(pdf: Path, dpi: int = 200) -> bytes:
    with fitz.open(str(pdf)) as d:
        return d[0].get_pixmap(dpi=dpi).tobytes("png")


def scan_pdf(png: bytes, dst: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4, no text layer
    page.insert_image(page.rect, stream=png)
    doc.save(str(dst))


def image_docx(png: bytes, dst: Path) -> None:
    ct = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/'
          'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
          'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" '
          'ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/'
          'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
            'package/2006/relationships"><Relationship Id="rId1" Type="' + R + '/officeDocument" '
            'Target="word/document.xml"/></Relationships>')
    doc_rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
                'package/2006/relationships"><Relationship Id="rId5" Type="' + R + '/image" '
                'Target="media/image1.png"/></Relationships>')
    body = ('<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main" xmlns:r="' + R + '" xmlns:a="http://schemas.openxmlformats.org/'
            'drawingml/2006/main"><w:body><w:p><w:r><w:drawing><a:blip r:embed="rId5"/></w:drawing></w:r></w:p>'
            '</w:body></w:document>')
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        z.writestr("word/document.xml", body)
        z.writestr("word/media/image1.png", png)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=BEST_WEIGHTS)
    args = ap.parse_args()
    cv = args.cv or sorted(PDF_DIR.glob("*.pdf"))[0]
    OUT.mkdir(parents=True, exist_ok=True)
    png = page_png(cv)
    scan_pdf(png, OUT / "scan.pdf")
    image_docx(png, OUT / "scan.docx")

    pipe = CVLayoutPipeline(args.weights)
    for f in ("scan.pdf", "scan.docx"):
        res = pipe.run(OUT / f)
        (OUT / f"{f}.md").write_text(res.to_markdown(), encoding="utf-8")
        assert res.pages and not res.pages[0].has_text_layer, f"{f}: should be treated as image-only"
        assert res.sections and any(s.text.strip() for s in res.sections), f"{f}: no OCR text in sections"
        print(f"{f}: {len(res.sections)} sections, sources={sorted({r.source for r in res.regions})}, "
              f"labels={[s.label for s in res.sections]}")
    print(f"OK -> {OUT}  (source CV: {cv.name})")


if __name__ == "__main__":
    main()
