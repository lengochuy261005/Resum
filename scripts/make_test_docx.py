"""Build small synthetic DOCX CVs (stdlib only) to test the DOCX branch: heading styles, a two-column
layout table and text boxes. Content is made up; output goes to outputs/tests/docx_test/.

    python scripts/make_test_docx.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "outputs" / "tests" / "docx_test"
W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

CT = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
      '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
      '<Default Extension="xml" ContentType="application/xml"/>'
      '<Override PartName="/word/document.xml" '
      'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
      '<Override PartName="/word/styles.xml" '
      'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
        'officeDocument" Target="word/document.xml"/></Relationships>')
STYLES = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {W_NS}>'
          '<w:style w:type="paragraph" w:styleId="Normal"><w:name w:val="Normal"/>'
          '<w:rPr><w:sz w:val="22"/></w:rPr></w:style>'
          '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>'
          '<w:rPr><w:b/><w:sz w:val="28"/></w:rPr></w:style>'
          '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>'
          '<w:rPr><w:b/><w:sz w:val="40"/></w:rPr></w:style></w:styles>')


def p(text: str, style: str | None = None, bold: bool = False, size: int | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    rpr = ("<w:rPr>" + ("<w:b/>" if bold else "") + (f'<w:sz w:val="{size * 2}"/>' if size else "") + "</w:rPr>"
           if bold or size else "")
    return f'<w:p>{ppr}<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


def table(cols: list[list[str]]) -> str:
    cells = "".join(f"<w:tc>{''.join(c)}</w:tc>" for c in cols)
    return f"<w:tbl><w:tr>{cells}</w:tr></w:tbl>"


def textbox(paras: list[str]) -> str:
    return ('<w:p><w:r><w:pict><v:shape xmlns:v="urn:schemas-microsoft-com:vml"><v:textbox>'
            f'<w:txbxContent>{"".join(paras)}</w:txbxContent></v:textbox></v:shape></w:pict></w:r></w:p>')


def write(name: str, body: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W_NS}><w:body>{body}</w:body></w:document>'
    path = OUT / name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CT)
        z.writestr("_rels/.rels", RELS)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/document.xml", doc)
    return path


def main() -> None:
    a = write("docx_heading_styles.docx", "".join([
        p("Nguyễn Văn An", "Title"), p("Kỹ sư phần mềm"),
        p("Email: an.nguyen@example.com | 0903 123 456"), p("Địa chỉ: 12 Đường Lê Lợi, Quận 1, TP. Hồ Chí Minh"),
        p("Mục tiêu nghề nghiệp", "Heading1"), p("Phát triển hệ thống backend ổn định, mở rộng tốt."),
        p("Kinh nghiệm làm việc", "Heading1"), p("Kỹ sư phần mềm | 2021 - Hiện tại"), p("Công ty VietMind"),
        p("- Xây dựng API bằng Python, Django và Docker"),
        p("Học vấn", "Heading1"), p("Trường Đại học Bách khoa | 2016 - 2020"), p("Cử nhân Công nghệ thông tin"),
        p("Kỹ năng", "Heading1"), p("Python, SQL, Git, Docker"), p("Làm việc nhóm"),
        p("Chứng chỉ", "Heading1"), p("IELTS 7.0"),
    ]))
    b = write("docx_two_column_table.docx", table([
        [p("TRẦN THỊ BÌNH", bold=True, size=20), p("Graphic Designer"), p("LIÊN HỆ", bold=True, size=13),
         p("binh.tran@example.com"), p("0912 345 678"), p("KỸ NĂNG", bold=True, size=13),
         p("Photoshop"), p("Illustrator"), p("Figma")],
        [p("KINH NGHIỆM LÀM VIỆC", bold=True, size=13), p("Nhân viên thiết kế đồ họa | 2020 - 2024"),
         p("Công ty Truyền thông ABC"), p("- Thiết kế ấn phẩm, banner cho chiến dịch"),
         p("HỌC VẤN", bold=True, size=13), p("Đại học Mỹ thuật | 2016 - 2020"), p("Cử nhân Thiết kế đồ họa")],
    ]))
    c = write("docx_text_boxes.docx", "".join([
        textbox([p("LÊ MINH CHÂU", bold=True, size=20), p("Chuyên viên tuyển dụng"), p("chau.le@example.com")]),
        textbox([p("KINH NGHIỆM", bold=True, size=13), p("Chuyên viên tuyển dụng | 2019 - 2025"),
                 p("Công ty Cổ phần An Khang"), p("- Sàng lọc hồ sơ, phỏng vấn ứng viên")]),
        textbox([p("HỌC VẤN", bold=True, size=13), p("Đại học Kinh tế | 2015 - 2019"),
                 p("Cử nhân Quản trị nhân lực")]),
    ]))
    for path in (a, b, c):
        print("->", path)


if __name__ == "__main__":
    main()
