"""Build report v8 from v7: fill the NER results and update the parts that changed on 2026-12-06.

    python docs/bao_cao/scripts/build_v8.py

Inputs (read only): docs/bao_cao/Bao-cao-khoa-luan-trich-xuat-CV-v7.docx, outputs/ner/summary_20261206/summary.json,
outputs/ner/eval_20261206/*.json, outputs/ner/error_analysis_20261206/*/summary.json, data/processed/ner/v2/*.json,
outputs/records/e2e_20261206/test_cpu.jsonl. Output: docs/bao_cao/Bao-cao-khoa-luan-trich-xuat-CV-v8.docx
(v7 is not modified). Word fields (TOC, list of tables, SEQ numbers) are refreshed afterwards in Word.
"""
from __future__ import annotations

import copy
import json
import statistics as st
import sys
import zipfile
from collections import Counter
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ner.data import task_examples  # noqa: E402

SRC = ROOT / "docs/bao_cao/cu/Bao-cao-khoa-luan-trich-xuat-CV-v7.docx"
DST = ROOT / "docs/bao_cao/cu/Bao-cao-khoa-luan-trich-xuat-CV-v8.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
TYPES = ["PERSON", "ADDRESS", "JOB_TITLE", "ORG", "SCHOOL", "DEGREE", "MAJOR", "SKILL", "CERT"]


def q(tag: str) -> str:
    return f"{{{W}}}{tag}"


# ----------------------------------------------------------------------------- numbers
def vn(x: float, d: int = 1) -> str:
    """12345.6 -> '12.345,6' (Vietnamese separators)."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pm(m: dict) -> str:
    return f"{vn(100 * m['mean'])} ± {vn(100 * m['std'])}"


def load_inputs() -> dict:
    s = json.loads((ROOT / "outputs/ner/summary_20261206/summary.json").read_text())
    ev = {p.stem: json.loads(p.read_text())["results"] for p in (ROOT / "outputs/ner/eval_20261206").glob("*.json")}
    err = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
           for p in (ROOT / "outputs/ner/error_analysis_20261206").glob("*/summary.json")}
    data = {}
    for split in ("train", "test", "test_real"):
        tasks = json.loads((ROOT / f"data/processed/ner/v2/{split}.json").read_text(encoding="utf-8"))
        ex = [e for t in tasks for e in task_examples(t)]
        data[split] = {"cvs": len(tasks), "sections": len(ex), "words": sum(len(e.words) for e in ex),
                       "types": Counter(t[2:] for e in ex for t in e.tags if t.startswith("B-")),
                       "real": sum(bool(t["data"]["real_cv"]) for t in tasks)}
    recs = [json.loads(x) for x in (ROOT / "outputs/records/e2e_20261206/test_cpu.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"s": s, "ev": ev, "err": err, "data": data, "recs": recs}


# ----------------------------------------------------------------------------- xml builders
RPR_BASE = '<w:rFonts w:cs="Times New Roman"/>'


def run(text: str, bold: bool = False, italic: bool = False, size: int | None = None) -> str:
    rpr = RPR_BASE + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + (f'<w:sz w:val="{size}"/>' if size else "")
    t = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{t}</w:t></w:r>'


def rich(text: str, size: int | None = None) -> str:
    """'**bold** plain' -> runs."""
    out, bold = [], False
    for i, part in enumerate(text.split("**")):
        if part:
            out.append(run(part, bold=bool(i % 2), size=size))
    return "".join(out)


def para(text: str) -> str:
    return (f'<w:p><w:pPr><w:ind w:firstLine="567"/><w:jc w:val="both"/><w:rPr>{RPR_BASE}</w:rPr></w:pPr>'
            f'{rich(text)}</w:p>')


def code(text: str) -> str:
    return (f'<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/><w:spacing w:after="0" w:line="240" '
            f'w:lineRule="auto"/><w:ind w:left="283"/><w:rPr>{RPR_BASE}</w:rPr></w:pPr>{run(text, size=22)}</w:p>')


def caption(chapter: int, title: str, kind: str = "Bảng") -> str:
    return (f'<w:p><w:pPr><w:pStyle w:val="Caption"/><w:keepNext/><w:spacing w:after="200"/><w:jc w:val="center"/>'
            f'<w:rPr>{RPR_BASE}</w:rPr></w:pPr>{run(f"{kind} {chapter}.", bold=True)}'
            f'<w:r><w:rPr>{RPR_BASE}</w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:rPr>{RPR_BASE}</w:rPr><w:instrText xml:space="preserve"> SEQ {kind} \\* ARABIC \\s 1 </w:instrText></w:r>'
            f'<w:r><w:rPr>{RPR_BASE}</w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr>{RPR_BASE}<w:noProof/></w:rPr><w:t>0</w:t></w:r>'
            f'<w:r><w:rPr>{RPR_BASE}</w:rPr><w:fldChar w:fldCharType="end"/></w:r>{run(". " + title)}</w:p>')


def table(header: list[str], rows: list[list[str]], widths: list[int], bold_rows: set[int] = frozenset()) -> str:
    def cell(text, w, head=False, left=False, bold=False):
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="D9E2F3"/>' if head else ""
        jc = "" if left else '<w:jc w:val="center"/>'
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}</w:tcPr><w:p><w:pPr><w:spacing w:after="20" '
                f'w:line="276" w:lineRule="auto"/>{jc}<w:rPr>{RPR_BASE}</w:rPr></w:pPr>'
                f'{run(text, bold=head or bold, size=22)}</w:p></w:tc>')
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    trs = ['<w:tr><w:trPr><w:tblHeader/><w:jc w:val="center"/></w:trPr>'
           + "".join(cell(h, w, head=True) for h, w in zip(header, widths, strict=True)) + "</w:tr>"]
    for i, r in enumerate(rows):
        trs.append('<w:tr><w:trPr><w:jc w:val="center"/></w:trPr>'
                   + "".join(cell(c, w, left=j == 0, bold=i in bold_rows) for j, (c, w) in enumerate(zip(r, widths, strict=True)))
                   + "</w:tr>")
    return (f'<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="{sum(widths)}" w:type="dxa"/>'
            f'<w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" '
            f'w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>'
            + "".join(trs) + "</w:tbl>")


def frag(xml: str) -> list:
    root = etree.fromstring(f'<w:body xmlns:w="{W}">{xml}</w:body>')
    return list(root)


# ----------------------------------------------------------------------------- document edits
class Doc:
    def __init__(self, xml: bytes) -> None:
        self.tree = etree.fromstring(xml)
        self.body = self.tree.find("w:body", NS)

    @staticmethod
    def text(el) -> str:
        return "".join(el.itertext()) if el.tag == q("tbl") else "".join(t.text or "" for t in el.iter(q("t")))

    @staticmethod
    def style(el) -> str:
        s = el.find("w:pPr/w:pStyle", NS)
        return s.get(q("val")) if s is not None else ""

    def children(self) -> list:
        return list(self.body)

    def find(self, starts: str, heading: bool | None = None, contains: bool = False):
        hits = []
        for el in self.children():
            if el.tag != q("p"):
                continue
            t = self.text(el).replace(chr(160), " ")
            ok = (starts in t) if contains else t.startswith(starts)
            if ok and (heading is None or self.style(el).startswith("Heading") == heading):
                hits.append(el)
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} paragraphs match {starts!r}")
        return hits[0]

    def replace_section_body(self, heading: str, xml: str) -> None:
        """Replace everything between a heading and the next heading of any level."""
        h = self.find(heading, heading=True)
        kids = self.children()
        i = kids.index(h) + 1
        while i < len(kids) and not (kids[i].tag == q("p") and self.style(kids[i]).startswith("Heading")):
            if kids[i].find(".//w:sectPr", NS) is not None:
                break  # keep section breaks
            self.body.remove(kids[i])
            i += 1
        self.insert_after(h, xml)

    def insert_after(self, el, xml: str) -> None:
        for new in reversed(frag(xml)):
            el.addnext(new)

    def replace_par(self, starts: str, xml: str, contains: bool = False) -> None:
        """Replace the runs of one paragraph; its own pPr (style, numbering, indent) is kept."""
        el = self.find(starts, heading=False, contains=contains)
        new = frag(xml)
        if len(new) != 1:
            raise ValueError("replace_par takes one paragraph")
        for child in list(el):
            if child.tag != q("pPr"):
                el.remove(child)
        for child in new[0]:
            if child.tag != q("pPr"):
                el.append(child)

    def sub_text(self, old: str, new: str, heading: bool | None = False) -> None:
        """Replace text inside one w:t (runs were merged by merge_runs semantics in v7)."""
        n = 0
        for t in self.body.iter(q("t")):
            if t.text and old in t.text:
                t.text = t.text.replace(old, new)
                t.set(XML_SPACE, "preserve")
                n += 1
        if n == 0 and not self._sub_across_runs(old, new):
            raise ValueError(f"text not found: {old!r}")

    def _sub_across_runs(self, old: str, new: str) -> bool:
        """Replace text that spans several w:t of one paragraph (e.g. a bold lead-in followed by plain text).
        The replacement takes the formatting of the run where the match starts."""
        done = False
        for p in self.body.iter(q("p")):
            ts = [t for t in p.iter(q("t")) if t.text]
            full = "".join(t.text for t in ts)
            i = full.find(old)
            if i < 0:
                continue
            j, pos = i + len(old), 0
            first = True
            for t in ts:
                a, b = pos, pos + len(t.text)
                pos = b
                if b <= i or a >= j:
                    continue
                keep_l = t.text[: max(0, i - a)]
                keep_r = t.text[max(0, j - a):] if j < b else ""
                t.text = keep_l + (new if first else "") + keep_r
                t.set(XML_SPACE, "preserve")
                first = False
            done = True
        return done

    def tostring(self) -> bytes:
        return etree.tostring(self.tree, xml_declaration=True, encoding="UTF-8", standalone=True)


# ----------------------------------------------------------------------------- content
def build(doc: Doc, I: dict) -> None:
    s, ev, err, data, recs = I["s"], I["ev"], I["err"], I["data"], I["recs"]
    crf, nocrf, nosec = s["phobert_crf"], s["phobert_nocrf"], s["phobert_nosec"]
    f_test, f_real = crf["test"]["micro_f1"]["mean"], crf["test_real"]["micro_f1"]["mean"]
    n_seed = len(crf["seeds"])
    tot = sum((data[k]["types"] for k in data), Counter())
    n_ent = sum(tot.values())
    t_lay = st.mean(r["timings_sec"]["layout"] for r in recs)
    t_ner = st.mean(r["timings_sec"]["ner"] for r in recs)
    t_tot = st.mean(r["timings_sec"]["total"] for r in recs)
    t_max = max(r["timings_sec"]["total"] for r in recs)
    v1 = ev["phobert_crf_merged_20261206"]
    v1_real_old = 100 * v1["Data_NER\\test_real.json"]["micro"]["f1"]
    v1_real_new = 100 * v1["Data_NER_v2\\test_real.json"]["micro"]["f1"]
    v1_test_old = 100 * v1["Data_NER\\test.json"]["micro"]["f1"]
    v1_test_new = 100 * v1["Data_NER_v2\\test.json"]["micro"]["f1"]
    e_real, e_test = err["test_real"]["total"], err["test"]["total"]

    # --- TÓM TẮT / ABSTRACT
    doc.replace_par("Mỗi đợt tuyển dụng, bộ phận nhân sự phải đọc hàng trăm CV", para(
        "Phần lớn CV tiếng Việt được tạo từ các mẫu trực tuyến có bố cục hai cột, khối màu và tiêu đề song ngữ, khiến các "
        "bộ phân tích CV dựa trên văn bản thuần dễ đặt sai thông tin. Khóa luận xây dựng một hệ thống trích xuất thông tin "
        "tự động từ CV tiếng Việt theo bốn giai đoạn: (1) đọc tài liệu và kiểm tra lớp văn bản, (2) phát hiện các phần "
        "(section) của CV theo 9 lớp bố cục, (3) nhận dạng thực thể định danh (NER) trong từng phần, và (4) chuẩn hóa thành "
        "một bản ghi JSON có cấu trúc; kèm hai ứng dụng chạy hoàn toàn cục bộ là so khớp CV với mô tả công việc (JD) và hỏi "
        "đáp trên kho CV."))
    doc.replace_par("Điểm xuất phát của đề tài là một quan sát thực nghiệm trên dữ liệu", para(
        "Đề tài thu thập 290 CV (326 trang, 98,8% có lớp văn bản) và gán nhãn bố cục 9 lớp cho 289 CV (2.170 hộp). Trên tập "
        "kiểm thử 29 CV, năm pipeline phát hiện section được so sánh ở mức dòng, kèm khoảng tin cậy bootstrap theo CV. Bộ luật "
        "đọc trực tiếp cấu trúc PDF (cỡ chữ, chữ đậm, tọa độ, từ điển tiêu đề song ngữ) không cần dữ liệu huấn luyện, chạy "
        "trên CPU và đạt macro-F1 69,2%; thêm bộ phân loại dòng BiGRU, vẫn chạy trên CPU, nâng lên 79,1%; YOLO11s kết hợp "
        "LayoutLMv3 đạt cao nhất, 84,5% (độ chính xác theo dòng 93,3%), hơn bộ luật 15,3 điểm. Mô hình chỉ đọc chữ (PhoBERT) "
        "quá khớp với tập huấn luyện, cho thấy thông tin bố cục quan trọng hơn nội dung chữ trong bài toán này."))
    doc.replace_par("Với giai đoạn NER, khóa luận thiết kế bộ nhãn 9 loại thực thể", para(
        "Với giai đoạn NER, khóa luận thiết kế bộ nhãn 9 loại thực thể cho miền tuyển dụng, tách các trường có định dạng cố "
        "định (email, số điện thoại, URL, ngày tháng) sang biểu thức chính quy, và huấn luyện mô hình PhoBERT-CRF có tiền tố "
        f"tên section trên 290 CV ({vn(n_ent, 0)} thực thể; 226 CV được mô hình ngôn ngữ lớn gán trước rồi người duyệt và "
        "sửa), chia theo mẫu thiết kế để tập kiểm thử không chứa mẫu đã gặp khi huấn luyện. Mô hình đạt F1 thực thể (strict) "
        f"{vn(100 * f_test)}% trên 36 CV kiểm thử và {vn(100 * f_real)}% trên 8 CV thật (trung bình {n_seed} seed). Khóa luận "
        "cũng phát hiện và sửa lỗi vỡ âm tiết khi đọc PDF xuất từ các nền tảng tuyển dụng (“Ch ứ ng ch ỉ”). Hệ thống được "
        f"đóng gói thành một lệnh trích xuất đầu cuối (trung bình {vn(t_tot, 2)} giây/CV trên CPU với PDF có lớp văn bản), "
        "ứng dụng web CV Hub cho bộ phận nhân sự (tải nhiều CV, xem và sửa kết quả, sàng lọc ứng viên theo JD), một bản web "
        "chạy hoàn toàn trong trình duyệt và một ML backend cho Label Studio."))
    doc.sub_text("YOLO, PhoBERT, CRF, nhận dạng thực thể định danh", "YOLO, LayoutLMv3, PhoBERT-CRF, nhận dạng thực thể định danh")
    doc.replace_par("This thesis builds a four-stage information extraction system", para(
        "Most Vietnamese résumés are built from online templates with two-column layouts, colour blocks and bilingual "
        "headings. This thesis builds a four-stage pipeline (document reading, section detection, section-aware named entity "
        "recognition and JSON normalisation) plus two fully local applications: CV–job matching and retrieval-augmented "
        "question answering. On 290 collected CVs, 289 annotated with 9 layout classes (2,170 boxes), five section-detection "
        "pipelines are compared line by line on a 29-CV test split with CV-level bootstrap intervals. A training-free "
        "PDF-structure rule parser reaches 69.2 macro-F1; adding a CPU BiGRU raises it to 79.1; YOLO11s with LayoutLMv3 "
        "refinement is best at 84.5 (93.3% line accuracy, +15.3 over rules), while a text-only PhoBERT classifier overfits. "
        f"A PhoBERT-CRF tagger with section prefixes, trained on {n_ent:,} entities split by template, reaches "
        f"{100 * f_test:.1f} strict entity F1 on held-out templates and {100 * f_real:.1f} on real CVs (mean of {n_seed} "
        f"seeds). An end-to-end command ({t_tot:.2f} s per CV on CPU), a web application for recruiters and an in-browser "
        "demo complete the system."))

    # --- 1.6 contributions
    doc.replace_par("Bộ dữ liệu 290 CV (326 trang)", contains=True, xml=para(
        "2. " f"Bộ dữ liệu 290 CV (326 trang): nhãn bố cục gán lại theo 9 lớp (2.170 hộp trên 289 CV) và nhãn NER 9 loại thực "
        f"thể ({vn(n_ent, 0)} thực thể), chia theo CV và theo mẫu thiết kế với seed cố định."))
    doc.replace_par("4. Mô hình NER Transformer-CRF có tiền tố section", para(
        f"4. Mô hình NER Transformer-CRF có tiền tố section và bộ nhãn 9 thực thể cho miền tuyển dụng, đạt F1 strict "
        f"{vn(100 * f_test)}% trên tập test và {vn(100 * f_real)}% trên CV thật, kèm thí nghiệm cắt bỏ CRF và tiền tố section "
        f"qua {n_seed} seed; quy trình gán nhãn có người trong vòng lặp (Label Studio + ML backend tự huấn luyện lại) và bộ gán "
        "nhãn yếu để gán trước toàn bộ 290 CV."))

    # --- 3.4.2, 3.5.2
    doc.sub_text("Mỗi trang được render ở 300 DPI và gán nhãn hộp cho 13 lớp.",
                 "Mỗi trang được render ở 300 DPI và gán nhãn hộp (bản đầu 13 lớp; bản gán lại cuối cùng 9 lớp, Mục 4.2).")
    doc.sub_text("Hướng B không phụ thuộc vào lớp văn bản nên là nhánh dự phòng cho ảnh scan.",
                 "Trọng số mặc định của pipeline (config.BEST_WEIGHTS) là YOLO11s tinh chỉnh từ COCO trên bộ 9 lớp "
                 "(models/v3/yolo11s_coco.pt, mAP@0,5:0,95 = 0,718 trên test, Mục 5.12). "
                 "Hướng B không phụ thuộc vào lớp văn bản nên là nhánh dự phòng cho ảnh scan.")
    doc.sub_text("bộ mã hóa PhoBERT-base-v2 (hoặc XLM-R-base)",
                 "bộ mã hóa PhoBERT-base (vinai/phobert-base, giấy phép MIT; có thể đổi sang PhoBERT-base-v2 hoặc XLM-R-base "
                 "qua tham số --model)")

    # --- 4.3 data
    tr, te, rl = data["train"], data["test"], data["test_real"]
    rows = [[t, str(tr["types"][t]), str(te["types"][t]), str(rl["types"][t]), str(tot[t])] for t in TYPES]
    rows.append(["Tổng", str(sum(tr["types"].values())), str(sum(te["types"].values())),
                 str(sum(rl["types"].values())), str(n_ent)])
    rows.append(["Số CV (CV thật)", f"{tr['cvs']} ({tr['real']})", f"{te['cvs']} ({te['real']})",
                 f"{rl['cvs']} ({rl['real']})", "290"])
    rows.append(["Số section / số từ", f"{tr['sections']} / {vn(tr['words'], 0)}", f"{te['sections']} / {vn(te['words'], 0)}",
                 f"{rl['sections']} / {vn(rl['words'], 0)}",
                 f"{tr['sections'] + te['sections'] + rl['sections']} / {vn(tr['words'] + te['words'] + rl['words'], 0)}"])
    doc.replace_section_body("4.3. Chuẩn bị dữ liệu NER", "".join([
        para("Lệnh python -m cvparse.pdf_layout data/raw/cv --out outputs/pdf_sections.jsonl --ls-tasks outputs/ner_tasks.json tạo một task "
             "Label Studio cho mỗi CV: văn bản là các section nối nhau bởi một dòng trống, vùng section do bộ luật dự đoán được "
             "điền sẵn để người gán nhãn sửa nếu sai. Cấu hình giao diện (ner/label_config.xml) có hai bộ nhãn: section và "
             "label (9 thực thể, phím tắt 1–9), độ chi tiết theo từ để biên thực thể khớp với cách tách từ của ner/data.py. Khi "
             "huấn luyện, ner/data.py tách mỗi CV trở lại thành các section theo vùng đã sửa, chuyển sang nhãn BIO và loại các "
             "thực thể vắt qua ranh giới section."),
        para("**Nguồn nhãn.** Nhãn đến từ hai project Label Studio: “NER” gồm 64 CV gán tay hoàn toàn, và “claude test 2” gồm "
             "226 CV được một mô hình ngôn ngữ lớn gán trước rồi người làm khóa luận duyệt và sửa từng CV. CV có nhãn ở cả hai "
             "project giữ bản gán tay. Bộ gán nhãn yếu (Mục 3.7) chỉ dùng để gợi ý, không dùng làm nhãn đánh giá. Script "
             "ner/build_dataset.py (cấu hình build_dataset.yaml, seed 42) gộp hai project, làm sạch và chia dữ liệu; kết quả nằm "
             "trong thư mục data/processed/ner/v1 kèm report.json ghi lại mọi bước."),
        para("**Làm sạch.** CV_161 (CV tiếng Anh) bị loại. 24 CV mẫu chứa đoạn văn giả lorem ipsum (tổng 19.065 ký tự); các vùng "
             "section và thực thể được cắt bỏ phần này, vùng chỉ còn lorem bị loại. Theo quy ước gán nhãn, bằng tốt nghiệp THPT "
             "không tính là DEGREE. Khoảng trắng ở biên thực thể và section được loại bỏ."),
        para("**Chia dữ liệu theo mẫu.** CV_253 trở đi là CV thật (31 CV, lấy từ các nền tảng tuyển dụng như TopCV), các CV "
             "trước đó được tạo từ mẫu thiết kế (Canva…). Nhiều CV dùng chung một mẫu và chỉ khác nội dung, nên nếu chia ngẫu "
             "nhiên thì mô hình sẽ gặp lại bố cục và cụm từ của tập test khi huấn luyện. Hai CV được coi là cùng mẫu khi độ chứa "
             "shingle 4-gram của chúng từ 0,4 trở lên; có 27 nhóm gồm từ hai CV trở lên. 15% số nhóm mẫu được đưa vào test "
             "(36 CV), 8 CV thật (7 nhóm) làm tập test_real, phần còn lại là train (246 CV, trong đó 41 CV thật). Tập dev gồm 25 "
             "CV, tách khỏi train theo nguyên nhóm mẫu (seed 42) bằng ner/train.py. Bảng 4.1 thống kê số thực thể."),
        caption(4, "Số thực thể NER theo loại và theo tập (data/processed/ner/v2)"),
        table(["Loại", "Train", "Test", "Test thật", "Tổng"], rows, [3072, 1500, 1500, 1500, 1500], bold_rows={len(TYPES)}),
        para("SKILL, JOB_TITLE và ORG chiếm 64% số thực thể; ADDRESS và CERT ít nhất, mỗi loại khoảng 200. Tập test_real không có "
             "DEGREE vì tám CV thật này ghi học vấn dưới dạng tên trường và chuyên ngành."),
        para("**Nhiễu đã biết.** build_dataset.py đánh dấu 80 CV hai cột có dòng của hai cột xen kẽ nhau và 19 CV có chữ bị tách "
             "rời. Khi phân tích lỗi NER (Mục 5.6), nhóm 19 CV này hóa ra không phải chữ giãn cách mà là âm tiết bị vỡ: các PDF "
             "xuất từ nền tảng tuyển dụng vẽ chữ có dấu bằng một font Type3 riêng, nên một âm tiết như “cổ” bị PyMuPDF trả về "
             "thành nhiều span liền nhau (“c” | “ổ”), còn cvparse/doc_reader.py lại nối các span bằng dấu cách, cho ra “Công ty c "
             "ổ ph ầ n”. Hàm join_spans mới chỉ chèn dấu cách khi khoảng hở giữa hai span lớn hơn 0,08 lần cỡ chữ; ngưỡng được "
             "chọn từ phân bố đo trên 290 CV (các cặp span thuộc cùng âm tiết có khoảng hở ≤ 0,05 lần cỡ chữ, khoảng cách giữa "
             "hai từ thật ≥ 0,10). Script scripts/fix_broken_syllables.py áp dụng cùng phép sửa lên văn bản đã gán nhãn và dời lại "
             "vị trí mọi thực thể, tạo thư mục data/processed/ner/v2: 55 CV được sửa, số nguyên âm có dấu đứng riêng lẻ giảm từ 2.825 xuống "
             f"307, số thực thể giữ nguyên {vn(n_ent, 0)} và không thực thể nào bị cắt giữa từ. data/processed/ner/v1 gốc được giữ nguyên."),
    ]))
    # later chapter-4 tables shift by one (new Bảng 4.1 comes first); fix the hard-coded references
    for el in doc.children():
        if el.tag == q("p") and doc.style(el) != "Caption":
            for t in el.iter(q("t")):
                if t.text and ("Bảng 4.4" in t.text or "Bảng 4.3" in t.text) and "Bảng 4.1 thống kê số thực thể" not in t.text:
                    t.text = t.text.replace("Bảng 4.4", "Bảng 4.5").replace("Bảng 4.3", "Bảng 4.4")

    # --- 4.8 training
    ep = crf["epochs_run"]
    doc.replace_section_body("4.8. Huấn luyện mô hình NER", "".join([
        para("ner/train.py đọc thẳng ba tệp đã chia sẵn và tự tách tập dev theo nhóm mẫu; chế độ cũ (--export, chia ngẫu nhiên "
             "theo CV một tệp export) vẫn được giữ. Lệnh huấn luyện mô hình chính và hai thí nghiệm cắt bỏ:"),
        code("python -m ner.train --train data\\processed\\ner\\v2\\train.json --test data\\processed\\ner\\v2\\test.json --test-real data\\processed\\ner\\v2\\test_real.json --model vinai/phobert-base --batch 8 --seed 42 --out experiments\\ner\\v2_phobert_crf_s42"),
        code("python -m ner.train ... --no-crf      --out experiments\\ner\\v2_phobert_nocrf_s42"),
        code("python -m ner.train ... --no-section  --out experiments\\ner\\v2_phobert_nosec_s42"),
        code("bash scripts/run_ner_ablation.sh      (3 cấu hình × seed 42, 1, 2, chạy tuần tự)"),
        code("python scripts/ner_summary.py --prefix v2_ --out outputs\\ner\\summary_20261206"),
        para("Siêu tham số giữ như Mục 3.5.2: AdamW, tốc độ học 2e-5 cho bộ mã hóa và 1e-3 cho tầng phát xạ và CRF, 10% khởi "
             "động, tối đa 20 epoch, dừng sớm sau 5 epoch không cải thiện micro-F1 trên dev, độ dài tối đa 256 subword. Kích "
             "thước batch là 8 để vừa GPU RTX 3050 4 GB; huấn luyện dùng độ chính xác hỗn hợp fp16, riêng CRF tính ở fp32. Mỗi lần "
             f"chạy dừng sau {vn(ep['mean'])} ± {vn(ep['std'])} epoch, epoch tốt nhất là {vn(crf['best_epoch']['mean'])} ± "
             f"{vn(crf['best_epoch']['std'])}, mất khoảng 15–25 phút. Chín lần chạy (3 cấu hình × 3 seed) mất tổng cộng khoảng "
             "3 giờ. Mỗi lần chạy ghi log.jsonl (loss huấn luyện và F1 dev từng epoch), best.pt (checkpoint có F1 dev cao nhất kèm "
             "cấu hình), test_metrics.json và test_real_metrics.json (P/R/F1 từng loại thực thể)."),
        para(f"F1 trên dev ({vn(100 * crf['dev_f1']['mean'])}% với mô hình chính) thấp hơn F1 trên test vì dev chứa nhóm mẫu "
             "CV_57 gồm 7 CV có cách trình bày khác thường; vì dev chỉ dùng để chọn epoch nên điều này không ảnh hưởng tới đánh "
             "giá. Mô hình dùng trong pipeline là seed 1, seed có F1 dev cao nhất (chọn theo dev, không theo test), được chép "
             "sang models/ner.pt (config.NER_WEIGHTS), đường dẫn mà ứng dụng CV Hub, demo Gradio, "
             "lệnh trích xuất đầu cuối và ML backend cùng đọc."),
    ]))

    # --- 5.3 / 5.4 note
    doc.insert_after(doc.find("5.3. Kết quả mô hình YOLO", heading=True), para(
        "Mục 5.3 và 5.4 trình bày vòng thí nghiệm đầu tiên trên bộ nhãn 13 lớp (tháng 10/2026). Phần này được giữ lại vì chứa "
        "các phân tích phương pháp (rò rỉ dữ liệu, so sánh luật với học máy) dẫn tới quyết định gán nhãn lại. Kết quả cuối cùng "
        "trên bộ nhãn 9 lớp, dùng cho các kết luận của khóa luận, nằm ở Mục 5.12."))

    # --- 5.6 NER results
    def row(name, r):
        return [name, pm(r["test"]["micro_p"]), pm(r["test"]["micro_r"]), pm(r["test"]["micro_f1"]),
                pm(r["test"]["macro_f1"]), pm(r["test_real"]["micro_f1"]), pm(r["test_real"]["macro_f1"])]
    t1 = [row("PhoBERT-CRF + tiền tố section (đề xuất)", crf), row("PhoBERT + softmax (--no-crf)", nocrf),
          row("PhoBERT-CRF, không tiền tố (--no-section)", nosec)]
    pt, pr = crf["test"]["per_type"], crf["test_real"]["per_type"]
    t2 = []
    for t in TYPES:
        real = [str(pr[t]["support"]), pm(pr[t]["f1"])] if pr.get(t, {}).get("support") else ["0", "–"]
        t2.append([t, str(pt[t]["support"]), pm(pt[t]["p"]), pm(pt[t]["r"]), pm(pt[t]["f1"])] + real)
    d_crf_t = 100 * (crf["test"]["micro_f1"]["mean"] - nocrf["test"]["micro_f1"]["mean"])
    d_crf_r = 100 * (crf["test_real"]["micro_f1"]["mean"] - nocrf["test_real"]["micro_f1"]["mean"])
    d_crf_rm = 100 * (crf["test_real"]["macro_f1"]["mean"] - nocrf["test_real"]["macro_f1"]["mean"])
    d_sec_t = 100 * (crf["test"]["micro_f1"]["mean"] - nosec["test"]["micro_f1"]["mean"])
    d_sec_r = 100 * (crf["test_real"]["micro_f1"]["mean"] - nosec["test_real"]["micro_f1"]["mean"])
    worst_real = sorted((t for t in pr if pr[t].get("support")), key=lambda t: pr[t]["f1"]["mean"])[:2]
    sign = lambda x: f"+{vn(x)}" if x >= 0 else f"−{vn(-x)}"  # noqa: E731
    doc.replace_section_body("5.6. Đánh giá mô hình NER", "".join([
        para(f"Mọi số liệu là F1 strict theo thực thể (đúng cả biên lẫn loại, như seqeval), trung bình ± độ lệch chuẩn qua "
             f"{n_seed} seed (42, 1, 2), trên hai tập độc lập: test gồm 36 CV mẫu thuộc các nhóm mẫu không có trong train "
             f"({crf['test']['support']} thực thể) và test_real gồm 8 CV thật ({crf['test_real']['support']} thực thể). Mọi "
             "mô hình huấn luyện trên data/processed/ner/v2 (Mục 4.3)."),
        caption(5, "Kết quả NER trên tập test và tập CV thật (F1 strict theo thực thể, %)"),
        table(["Cấu hình", "Test P", "Test R", "Test micro-F1", "Test macro-F1", "Thật micro-F1", "Thật macro-F1"],
              t1, [2472, 1100, 1100, 1100, 1100, 1100, 1100], bold_rows={0}),
        caption(5, "Kết quả NER theo loại thực thể của mô hình đề xuất (%)"),
        table(["Thực thể", "Số lượng (test)", "P", "R", "F1", "Số lượng (thật)", "F1 (thật)"],
              t2, [1872, 1200, 1200, 1200, 1200, 1200, 1200]),
        para(f"**Kết quả chung.** Mô hình đề xuất đạt micro-F1 {pm(crf['test']['micro_f1'])}% trên test. Các loại có hình thức "
             "ổn định như DEGREE và ORG đạt trên 90%, PERSON, ADDRESS, SCHOOL và SKILL quanh 89–90%, CERT thấp nhất vì chứng chỉ được viết rất tự do (tên "
             "khóa học, điểm số, đơn vị cấp). Trên CV thật, micro-F1 giảm còn "
             f"{pm(crf['test_real']['micro_f1'])}%: CV thật dài hơn, ít dùng tiêu đề chuẩn và trộn nhiều cách trình bày mà CV "
             f"mẫu không có. Hai loại thấp nhất trên CV thật là {worst_real[0]} và {worst_real[1]}. Với chỉ 8 CV và "
             f"{crf['test_real']['support']} thực thể, một vài lỗi đã làm F1 từng loại thay đổi nhiều điểm, nên các số trên "
             "test_real cần được hiểu là ước lượng thô."),
        para(f"**Đóng góp của CRF.** Bỏ CRF (softmax từng token) làm micro-F1 giảm {sign(d_crf_t)} điểm trên test và "
             f"{sign(d_crf_r)} điểm trên CV thật; macro-F1 trên CV thật thay đổi {sign(d_crf_rm)} điểm. Các chênh lệch này nằm "
             "trong độ lệch chuẩn giữa các seed, nên trên dữ liệu hiện tại CRF không cho cải thiện rõ rệt. CRF vẫn được giữ vì "
             "bảo đảm chuỗi BIO hợp lệ (không có I- đứng sau O) và không làm chậm suy luận đáng kể; lợi ích với thực thể dài mà "
             "[19] báo cáo có thể cần tập dữ liệu lớn hơn mới đo được."),
        para(f"**Tiền tố section (RQ3).** So với mô hình không có tiền tố, thêm tên section vào đầu đoạn thay đổi micro-F1 "
             f"{sign(d_sec_t)} điểm trên test và {sign(d_sec_r)} điểm trên CV thật. Chênh lệch này nhỏ so với độ lệch chuẩn giữa "
             "các seed, nên khóa luận không kết luận rằng tiền tố section giúp ích rõ rệt trên dữ liệu hiện tại. Một lý do là "
             "văn bản đưa vào mô hình đã được tách theo section, nên ngữ cảnh của bản thân đoạn văn (ví dụ dòng có ngày tháng và "
             "tên công ty) đã đủ để phân biệt ORG với SCHOOL trong phần lớn trường hợp."),
        para(f"**Phân tích lỗi.** scripts/ner_error_analysis.py chia mỗi lỗi của mô hình vào một nhóm. Trên test_real, mô hình "
             f"đúng {e_real.get('correct', 0)} thực thể; lỗi gồm {e_real.get('spurious', 0)} thực thể thừa, "
             f"{e_real.get('boundary', 0)} lệch biên, {e_real.get('missed', 0)} bỏ sót và "
             f"{e_real.get('wrong_type', 0) + e_real.get('both', 0)} sai loại (trên test: {e_test.get('boundary', 0)} lệch biên, "
             f"{e_test.get('spurious', 0)} thừa, {e_test.get('missed', 0)} bỏ sót). Lỗi lệch biên thường là thiếu hoặc thừa từ đầu "
             "(“Nhân viên chăm sóc khách hàng” chỉ bắt được “viên chăm sóc khách hàng”) hoặc gộp hai dòng liền nhau. Một phần "
             "thực thể “thừa” thực chất là nhãn chưa nhất quán: Word, Excel, PowerPoint được gán SKILL ở CV này nhưng bỏ trống ở "
             "CV khác. Nhầm loại ít gặp: trên test chủ yếu là ORG bị gán thành JOB_TITLE, trên CV thật là tên tổ chức cấp "
             "chứng chỉ (ví dụ trung tâm đào tạo) bị gộp vào CERT."),
        para(f"**Ảnh hưởng của lỗi vỡ âm tiết.** Mô hình đầu tiên huấn luyện trên data/processed/ner/v1 (chưa sửa) đạt {vn(v1_test_old)}% trên "
             f"test và {vn(v1_real_old)}% trên CV thật. Chỉ cần sửa văn bản đầu vào lúc suy luận (data/processed/ner/v2), cùng mô hình đó "
             f"đạt {vn(v1_test_new)}% và {vn(v1_real_new)}%, tức tăng {sign(v1_real_new - v1_real_old)} điểm trên CV thật mà không "
             "cần huấn luyện lại, vì 5/8 CV thật trong test_real có chữ bị vỡ. Huấn luyện lại trên dữ liệu đã sửa cho kết quả "
             "nằm trong khoảng dao động giữa các seed; lợi ích chính của bản sửa nằm ở bước đọc PDF, nơi bộ luật nhận thêm 11 "
             "tiêu đề section (74 → 85) trên 18 CV bị vỡ nặng."),
    ]))

    # --- 5.9 readiness
    n = len(recs)
    doc.sub_text("Trường kỹ năng và số năm kinh nghiệm phụ thuộc vào mô hình NER chưa huấn luyện và lỗi mốc thời gian đã nêu, "
                 "nên chưa sẵn sàng.",
                 f"Mô hình NER đạt F1 {vn(100 * f_test)}% trên CV mẫu và {vn(100 * f_real)}% trên CV thật: đủ để điền sẵn họ tên, "
                 "trường, công ty, vị trí và kỹ năng cho nhân sự kiểm tra, nhưng chưa đủ để lọc tự động. Lệnh trích xuất đầu cuối "
                 f"(python -m cvparse.structure) chạy trên {n} CV của hai tập test hết trung bình {vn(t_tot, 2)} giây/CV trên CPU "
                 f"(đọc và tách section {vn(t_lay, 2)} giây, NER {vn(t_ner, 2)} giây, chậm nhất {vn(t_max, 2)} giây), tìm được họ "
                 f"tên ở {sum(bool(r['name']) for r in recs)}/{n} CV, email ở "
                 f"{sum(bool(r['contacts'].get('email')) for r in recs)}/{n} và số điện thoại ở "
                 f"{sum(bool(r['contacts'].get('phone')) for r in recs)}/{n}. Nhánh ảnh scan (YOLO + OCR) chậm hơn nhiều, khoảng "
                 "25 giây/trang trên CPU.")
    doc.sub_text("(1) hoàn tất NER và đo độ chính xác đầu-cuối theo trường;",
                 "(1) gán thêm nhãn NER cho CV thật (hiện chỉ 31 CV) và đo độ chính xác đầu-cuối theo trường;")
    doc.sub_text("(5) lưu ý giấy phép AGPL-3.0 của PhoBERT-v2 nếu cung cấp dịch vụ qua mạng;",
                 "(5) mô hình hiện dùng PhoBERT-base bản đầu (giấy phép MIT); nếu đổi sang PhoBERT-base-v2 thì phải tuân theo "
                 "giấy phép AGPL-3.0 khi cung cấp dịch vụ qua mạng;")

    # --- 5.12 rules after the reader fix
    doc.insert_after(doc.find("Với dữ liệu mới, mọi phương pháp học máy đều vượt bộ luật.", heading=False, contains=True), para(
        "Sau khi sửa cách nối span (Mục 4.3), bộ luật được chấm lại theo cùng quy trình: macro-F1 trên test là 69,3% (trước "
        "đó 69,2%), trên val 74,9% (trước đó 74,8%). Tập test bố cục gần như không chứa CV bị vỡ âm tiết nên con số gần như "
        "không đổi; trên 18 CV bị vỡ nặng, số tiêu đề section được nhận ra tăng từ 74 lên 85 "
        "(outputs/layout_experiments/rules_after_spanfix/)."))

    # --- 7.1 / 7.2 / 7.3
    doc.replace_par("– Mô hình NER PhoBERT-CRF có tiền tố section, bộ nhãn 9 thực thể", para(
        f"– Mô hình NER PhoBERT-CRF có tiền tố section, huấn luyện trên 290 CV ({vn(n_ent, 0)} thực thể) chia theo mẫu, đạt "
        f"F1 strict {vn(100 * f_test)}% trên tập test và {vn(100 * f_real)}% trên CV thật (trung bình {n_seed} seed); "
        "cả tầng CRF lẫn tiền tố section đều chưa cho thấy cải thiện vượt mức dao động giữa các seed (RQ3). Sửa lỗi vỡ âm tiết khi "
        f"đọc PDF giúp mô hình tăng {sign(v1_real_new - v1_real_old)} điểm trên CV thật mà không cần huấn luyện lại."))
    doc.replace_par("– Nhãn NER mới là nhãn yếu, chưa được người sửa", para(
        "– Phần lớn nhãn NER (226/290 CV) được mô hình ngôn ngữ lớn gán trước rồi người duyệt, chưa đo độ đồng thuận giữa hai "
        "người gán độc lập; một số thực thể (ví dụ tên phần mềm văn phòng là SKILL hay không) còn gán chưa nhất quán. Tập CV "
        f"thật để đánh giá NER chỉ có 8 CV ({crf['test_real']['support']} thực thể) nên khoảng tin cậy còn rộng."))
    doc.replace_par("– YOLO v2 mới được huấn luyện từ đầu", para(
        "– Khoảng 80 CV hai cột vẫn có dòng của hai cột xen kẽ khi đọc từ lớp văn bản; thứ tự đọc sai làm vỡ thực thể và có thể "
        "đưa email hoặc URL bị ngắt dòng ra xa phần còn lại của nó. Nhánh ảnh scan chậm (khoảng 25 giây/trang trên CPU) do OCR."))
    doc.replace_par("– Hoàn tất gán nhãn NER (ưu tiên đo đồng thuận", para(
        "– Gán thêm nhãn NER cho CV thật và đo đồng thuận giữa hai người gán trên khoảng 30 CV; thống nhất quy ước cho các "
        "trường hợp còn mơ hồ (phần mềm văn phòng, chứng chỉ ngoại ngữ kèm điểm). So sánh PhoBERT-base với PhoBERT-base-v2 và "
        "XLM-R, và thử tách từ tiếng Việt (RDRSegmenter) đúng như cách PhoBERT được tiền huấn luyện."))

    # --- Appendix B commands
    doc.insert_after(doc.find("Phụ lục B. Lệnh tái lập kết quả", heading=True), "".join([
        para("Các lệnh bổ sung ngày 06/12/2026 (dữ liệu NER, huấn luyện NER và trích xuất đầu cuối):"),
        code("python scripts/fix_broken_syllables.py --src data/processed/ner/v1 --dst data/processed/ner/v2 --cv-dir data/raw/cv"),
        code("bash scripts/run_ner_ablation.sh"),
        code("python scripts/ner_summary.py --prefix v2_ --out outputs/ner/summary_20261206"),
        code("python scripts/ner_eval.py --ckpt experiments/ner/v2_phobert_crf_s42/best.pt --tasks data/processed/ner/v2/test.json data/processed/ner/v2/test_real.json"),
        code("python scripts/ner_error_analysis.py --ckpt models/ner.pt --tasks data/processed/ner/v2/test_real.json --out outputs/ner/error_analysis_20261206/test_real"),
        code("python -m cvparse.structure data/raw/cv/CV_259.pdf scans/ --out outputs/records/records.jsonl --md-dir outputs/markdown"),
    ]))


# ----------------------------------------------------------------------------- figures (media parts)
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"
FIG_WIDTH = 5760000  # 16 cm in EMU (A4 text width)


class Media:
    """Image parts to replace or add, plus the relationship part they need."""

    def __init__(self, rels_xml: bytes) -> None:
        self.rels = etree.fromstring(rels_xml)
        self.files: dict[str, bytes] = {}

    def target(self, rid: str) -> str:
        return next(r.get("Target") for r in self.rels if r.get("Id") == rid)

    def add(self, name: str, data: bytes) -> str:
        ids = {r.get("Id") for r in self.rels}
        rid = next(f"rIdV8{i}" for i in range(1, 100) if f"rIdV8{i}" not in ids)
        etree.SubElement(self.rels, f"{{{PR}}}Relationship", Id=rid, Target=f"media/{name}",
                         Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        self.files[f"word/media/{name}"] = data
        return rid


def png_size(data: bytes) -> tuple[int, int]:
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def set_extent(drawing_par, data: bytes, width: int = FIG_WIDTH, max_h: int = 8100000) -> None:
    w, h = png_size(data)
    cx, cy = width, round(width * h / w)
    if cy > max_h:
        cx, cy = round(max_h * w / h), max_h
    for tag in (f"{{{WP}}}extent", f"{{{A}}}ext"):
        for e in drawing_par.iter(tag):
            e.set("cx", str(cx))
            e.set("cy", str(cy))


def find_caption(doc: Doc, starts: str):
    """A table/figure caption (style Caption), not its entry in the list of tables/figures."""
    hits = [el for el in doc.children() if el.tag == q("p") and doc.style(el) == "Caption"
            and doc.text(el).replace(chr(160), " ").startswith(starts)]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} captions match {starts!r}")
    return hits[0]


def figure_par(doc: Doc, caption_start: str):
    """The paragraph holding the picture right above a figure caption."""
    cap = find_caption(doc, caption_start)
    prev = cap.getprevious()
    if prev is None or prev.find(f".//{{{A}}}blip") is None:
        raise ValueError(f"no picture above {caption_start!r}")
    return prev


def swap_figure(doc: Doc, media: Media, caption_start: str, png: Path) -> None:
    par = figure_par(doc, caption_start)
    data = png.read_bytes()
    rid = par.find(f".//{{{A}}}blip").get(f"{{{R}}}embed")
    media.files["word/" + media.target(rid)] = data
    set_extent(par, data)


def new_figure(doc: Doc, media: Media, like_caption: str, png: Path, name: str, doc_pr_id: int) -> str:
    """Copy the picture paragraph of an existing figure, pointing at a new image; returns its XML."""
    par = copy.deepcopy(figure_par(doc, like_caption))
    data = png.read_bytes()
    rid = media.add(name, data)
    par.find(f".//{{{A}}}blip").set(f"{{{R}}}embed", rid)
    for e in par.iter(f"{{{WP}}}docPr"):
        e.set("id", str(doc_pr_id))
        e.set("name", f"Picture {doc_pr_id}")
    set_extent(par, data)
    return etree.tostring(par, encoding="unicode")


def replace_table_after(doc: Doc, caption_start: str, xml: str) -> None:
    cap = find_caption(doc, caption_start)
    tbl = cap.getnext()
    if tbl is None or tbl.tag != q("tbl"):
        raise ValueError(f"no table after {caption_start!r}")
    new = frag(xml)[0]
    tbl.addprevious(new)
    doc.body.remove(tbl)


# ----------------------------------------------------------------------------- review fixes (06/12/2026)
def build_review(doc: Doc, I: dict, media: Media) -> None:
    """Fixes from the v7 review (reports/ra-soat-khoa-luan-v7-...md): one consistent main message (9-class results),
    corrected references, outdated paths, redrawn figures, and the CV Hub web application."""
    crf = I["s"]["phobert_crf"]
    f_real = 100 * crf["test_real"]["micro_f1"]["mean"]
    t_tot = st.mean(r["timings_sec"]["total"] for r in I["recs"])

    # --- 1.2 / 1.3 / 1.4 / 1.5 / 1.6 / 1.7
    doc.sub_text("quy trình đánh giá thống nhất cho ba họ phương pháp (luật, thị giác, phân loại dòng)",
                 "quy trình đánh giá thống nhất cho bốn họ phương pháp (luật, thị giác, phân loại dòng, mô hình đa phương thức)")
    doc.sub_text("một bộ dữ liệu CV tiếng Việt có nhãn bố cục 13 lớp (1.850 hộp trên 267 trang), một loại tài nguyên chưa có "
                 "bản công khai nào [16].",
                 "một bộ dữ liệu CV tiếng Việt có nhãn bố cục 9 lớp (2.170 hộp trên 315 trang của 289 CV); trong phạm vi khảo "
                 "sát, chúng tôi chưa tìm thấy bộ dữ liệu tương tự được công bố.")
    doc.sub_text("dùng PhoBERT, LayoutXLM hay LLM", "dùng PhoBERT hay LLM")
    doc.replace_par("– RQ1. Với CV có lớp văn bản", para(
        "– RQ1. Với CV có lớp văn bản, bộ luật đọc cấu trúc PDF đạt độ chính xác phát hiện section bao nhiêu so với các mô "
        "hình học dùng đặc trưng dòng (BiGRU), ảnh trang (YOLO) và vị trí kết hợp ảnh (LayoutLMv3), khi chấm trên cùng một "
        "tập dòng văn bản?"))
    doc.replace_par("– RQ2. Học một bộ phân loại dòng", para(
        "– RQ2. Học một bộ phân loại dòng từ đặc trưng bố cục (và từ nhãn của bộ luật) có cải thiện được bộ luật không, và "
        "nội dung chữ một mình (PhoBERT) có đủ để xác định section không?"))
    doc.replace_par("– RQ3. Thông tin về section", para(
        "– RQ3. Mô hình PhoBERT-CRF đạt bao nhiêu F1 cho 9 loại thực thể, tiền tố section và tầng CRF đóng góp bao nhiêu, và "
        "kết quả giữ được bao nhiêu khi chuyển từ CV mẫu sang CV thật?"))
    doc.replace_par("– RQ5. Bản ghi trích xuất", para(
        "– RQ5. Bản ghi trích xuất có dùng được để so khớp CV với JD và hỏi đáp trên kho CV không? Hai ứng dụng này được "
        "đánh giá ở mức thử nghiệm khả thi, với nhãn tự động."))
    doc.replace_par("Giới hạn: dữ liệu gồm 290 CV", para(
        "Giới hạn: tập kiểm thử bố cục nhỏ (29 CV) và nhiều CV tạo từ mẫu Canva; dữ liệu bố cục được chia theo CV, chưa chia "
        "theo mẫu thiết kế; phần lớn nhãn NER (226/290 CV) do mô hình ngôn ngữ lớn gán trước rồi người duyệt và sửa, chưa đo "
        "độ đồng thuận giữa hai người gán; nhánh ảnh scan chưa có dữ liệu thật để đánh giá; JD dùng để thử so khớp là JD mẫu "
        "tự soạn và chưa có nhãn mức độ phù hợp do người chấm."))
    doc.replace_par("3. So sánh có kiểm soát ba họ phương pháp", para(
        "3. So sánh có kiểm soát bốn họ phương pháp phát hiện section (luật, bộ phân loại dòng, YOLO, YOLO kết hợp mô hình "
        "ngôn ngữ hoặc LayoutLMv3) trên cùng tập dòng văn bản, với khoảng tin cậy bootstrap 95% theo CV và kiểm định chênh "
        "lệch ghép cặp. Trên bộ nhãn 9 lớp, cấu trúc PDF một mình đạt 69,2% macro-F1 mà không cần huấn luyện; thêm đặc trưng "
        "dòng (BiGRU, chạy trên CPU) đạt 79,1%; thêm vị trí và ảnh trang (YOLO11s + LayoutLMv3) đạt 84,5%; còn nội dung chữ "
        "một mình (PhoBERT) quá khớp. Kết quả nhất quán với nhận định của [6] rằng vị trí là tín hiệu chính, và được đo cho "
        "CV tiếng Việt."))
    doc.replace_par("5. Sản phẩm demo", para(
        "5. Sản phẩm: ứng dụng web CV Hub có máy chủ FastAPI cho bộ phận nhân sự (tải nhiều CV, xử lý nền, xem và sửa kết "
        "quả, sàng lọc theo JD, xuất CSV), ứng dụng web chạy trong trình duyệt (TypeScript, pdf.js, onnxruntime-web) và "
        "giao diện Gradio có các tab chạy pipeline, xuất Markdown, so khớp JD và hỏi đáp CV."))
    doc.sub_text("Chương 5 thiết kế tập kiểm thử, định nghĩa độ đo, phân tích kết quả và đánh giá thử nghiệm hai ứng dụng.",
                 "Chương 5 thiết kế tập kiểm thử, định nghĩa độ đo, phân tích kết quả và đánh giá thử nghiệm hai ứng dụng; "
                 "kết quả chính về phát hiện section là trên bộ nhãn 9 lớp (Mục 5.12), còn kết quả trên bộ nhãn 13 và 11 lớp "
                 "(Mục 5.3, 5.4, 5.11) được giữ lại như tiến trình thí nghiệm dẫn tới quyết định gán nhãn lại.")

    doc.sub_text("290 CV tiếng Việt, 1.850 hộp nhãn", "289 CV tiếng Việt, 2.170 hộp nhãn (9 lớp)")
    doc.sub_text("Vì tập kiểm thử chỉ có 26 CV,", "Vì tập kiểm thử nhỏ (26 CV với bộ 13 lớp, 29 CV với bộ 9 lớp),")
    doc.sub_text("lấy mẫu lại có hoàn lại 26 CV", "lấy mẫu lại có hoàn lại các CV của tập test")
    doc.sub_text("--model vinai/phobert-base-v2", "--model vinai/phobert-base")
    # --- chapter 3 (N1, N2)
    doc.sub_text(" Chế độ tinh chỉnh từ COCO hoặc DocLayNet chưa được chạy (Mục 7.3).", "")  # C6: done in 4.6 / 5.11
    doc.sub_text("cài đặt và so sánh ba hướng.", "cài đặt và so sánh bốn hướng (A–D).")
    doc.sub_text("[Nguyen & Nguyen, 2020]", "[12]")
    doc.sub_text("[Huang et al., 2022]", "[11]")

    # --- 4.10 products: CV Hub
    doc.sub_text("Hệ thống có ba giao diện:", "Hệ thống có bốn giao diện:")
    doc.sub_text("python scripts/ml_backend.py", "python labelstudio/run_ml_backend.py")
    doc.sub_text("python scripts/label_studio.py", "python labelstudio/label_studio.py")
    doc.sub_text("[Chèn ảnh chụp các tab Gradio mới (Match JD, Hỏi đáp CV) chụp trên máy chạy demo.]",
                 "Ứng dụng CV Hub ở Hình 4.5 và 4.6 có cùng chức năng so khớp JD trên toàn bộ kho hồ sơ.")
    doc.insert_after(doc.find("– Label Studio + ML backend", heading=False), para(
        "– Ứng dụng web CV Hub (python -m app.server, mở http://127.0.0.1:8000): ứng dụng có máy chủ dành cho bộ phận nhân "
        "sự, dùng đúng pipeline Python của khóa luận (mô tả ở cuối mục này)."))
    shots = ROOT / "outputs/app/screenshots"
    doc.insert_after(doc.find("Web demo có thêm tab", heading=False, contains=False), "".join([
        para("**Ứng dụng web CV Hub.** Hai giao diện trên phục vụ trình diễn từng CV. Để dùng trong quy trình tuyển dụng, đề "
             "tài xây dựng thêm ứng dụng CV Hub gồm máy chủ FastAPI (app/server.py) và giao diện web thuần HTML/JavaScript "
             "(app/web/). Người dùng kéo thả nhiều CV một lúc (PDF, DOCX, ảnh); máy chủ lưu tệp, bỏ qua CV trùng theo mã băm "
             "SHA-1 và xử lý lần lượt trong một luồng nền: PDF có lớp văn bản và DOCX đi nhánh luật, ảnh và PDF không có chữ đi "
             "nhánh YOLO + OCR, sau đó chạy NER PhoBERT-CRF (models/ner.pt) và chuẩn hóa bản ghi (cvparse.structure."
             "CVExtractor). Bản ghi được lưu trong SQLite (outputs/app/cvhub.sqlite)."),
        para("Mỗi hồ sơ hiển thị văn bản theo section với thực thể tô màu theo 9 loại, bản ghi JSON và thời gian xử lý. Nhân "
             "sự sửa trực tiếp họ tên, vị trí, liên hệ, kỹ năng và số năm kinh nghiệm, rồi đánh dấu “đã kiểm tra”; bản sửa được "
             "lưu riêng với kết quả máy nên có thể khôi phục, và cũng là dữ liệu để đo độ chính xác theo trường về sau. Danh "
             "sách hồ sơ tìm kiếm và lọc được theo tên, kỹ năng, số năm kinh nghiệm, xuất được CSV hoặc JSONL. Tab “Sàng lọc "
             "theo JD” dùng match.jd.Matcher (Mục 3.8) trên toàn bộ hồ sơ đã xử lý: người dùng dán JD hoặc chọn JD mẫu, đặt kỹ "
             "năng bắt buộc và chỉnh trọng số sáu thành phần; mỗi ứng viên có điểm từng thành phần, kỹ năng khớp, kỹ năng thiếu "
             "và cảnh báo thiếu kỹ năng bắt buộc. Kỹ năng do nhân sự thêm tay cũng được tính khi chấm điểm. Thử trên 9 CV gồm "
             "PDF, DOCX và ảnh scan, mọi CV đều xử lý xong, mỗi CV dưới 1 giây trên CPU với nhánh luật."),
        new_figure(doc, media, "Hình 4.4.", shots / "cvhub_ho_so_2x.png", "image_v8_cvhub1.png", 9101),
        caption(4, "Ứng dụng CV Hub: danh sách hồ sơ và trang chi tiết có thể sửa, thực thể tô màu theo loại", "Hình"),
        new_figure(doc, media, "Hình 4.4.", shots / "cvhub_sang_loc_jd_2x.png", "image_v8_cvhub2.png", 9102),
        caption(4, "Ứng dụng CV Hub: sàng lọc ứng viên theo JD Graphic Designer với kỹ năng bắt buộc Photoshop", "Hình"),
    ]))

    # --- chapter 5: frame 13-class rounds as history, the 9-class table as the main result
    doc.sub_text("Bảng 5.3 là kết quả chính của khóa luận:",
                 "Bảng 5.3 là kết quả của vòng thí nghiệm đầu trên bộ nhãn 13 lớp (kết quả chính trên bộ 9 lớp ở Bảng 5.14):")
    doc.sub_text("Trả lời RQ2 – học có cải thiện được bộ luật không? Chưa, ở mức có ý nghĩa thống kê.",
                 "Trả lời RQ2 trên bộ 13 lớp – học có cải thiện được bộ luật không? Chưa, ở mức có ý nghĩa thống kê (trên bộ "
                 "9 lớp gán lại thì có, Mục 5.12).")
    doc.sub_text("Trả lời RQ1 – luật so với YOLO.", "Trả lời RQ1 trên bộ 13 lớp – luật so với YOLO v2.")
    doc.sub_text("Macro-F1 test cao nhất (72,9%); không cần dữ liệu huấn luyện",
                 "Không cần dữ liệu huấn luyện; macro-F1 69,2% trên bộ 9 lớp (72,9% trên bộ 13 lớp), thấp hơn học máy 10–15 điểm")
    doc.sub_text("Kém luật 13,7 điểm macro-F1 trên test",
                 "Trên bộ 9 lớp hơn luật 12,0 điểm (YOLO11s – COCO); YOLO v2 trên bộ 13 lớp kém luật 13,7 điểm")
    doc.sub_text("13,1k CV thật", "13.100 CV thật (test 100)")
    doc.sub_text("làm giảm accuracy 0,932 → 0,907", "làm giảm accuracy 0,932 → 0,907 trên tập tổng hợp SynthResume")
    rows = [
        ["P1. Luật", "Lớp văn bản + sections.yaml", "74,8", "69,2 [60,9; 81,5]", "82,4", "—", "37"],
        ["P1'. Luật + BiGRU (lai)", "Luật, thay bằng BiGRU khi p ≥ 0,5", "86,7", "79,1 [71,5; 88,3]", "86,8",
         "+9,9 [+3,1; +15,3]", "44"],
        ["P2. YOLO26n", "Chiếu hộp YOLO26n lên dòng", "70,4", "82,0 [74,1; 91,9]", "87,9", "+12,8 [+2,7; +22,2]", "73"],
        ["P2'. YOLO11s", "Chiếu hộp YOLO11s lên dòng", "70,9", "81,2 [74,3; 89,7]", "88,6", "+12,0 [−1,9; +23,7]", "96"],
        ["P3a. YOLO + PhoBERT", "YOLO11s, hộp tinh chỉnh theo PhoBERT", "90,4", "80,5 [71,6; 86,7]", "83,5",
         "+11,3 [−1,2; +21,2]", "163"],
        ["P3b. YOLO + LayoutLMv3", "YOLO11s, hộp tinh chỉnh theo LayoutLMv3", "84,8", "84,5 [76,8; 92,0]", "93,3",
         "+15,3 [+4,6; +24,0]", "612"],
    ]
    replace_table_after(doc, "Bảng 5.14.", table(
        ["Pipeline", "Thành phần", "Val macro-F1", "Test macro-F1 [CI 95%]", "Test line acc", "Δ so với luật [CI 95%]",
         "ms/trang"], rows, [1700, 2100, 900, 1500, 900, 1500, 800], bold_rows={5}))
    doc.sub_text("Ba pipeline phát hiện section ở mức dòng trên tập test (%, 9 lớp)",
                 "Các pipeline phát hiện section ở mức dòng (%, 9 lớp)")
    doc.insert_after(find_caption(doc, "Bảng 5.14.").getnext(), para(
        "Ghi chú: tập test 29 CV (1.566 dòng có nhãn), tập val 25 CV. Khoảng tin cậy 95% ước lượng bằng bootstrap 1.000 lần "
        "lấy mẫu lại theo CV (seed 42); Δ là chênh lệch ghép cặp so với P1 trên cùng mẫu bootstrap. ms/trang tính trên GPU "
        "RTX 3050 cho các pipeline có YOLO hoặc Transformer, chưa gồm thời gian render trang. Nguồn: "
        "outputs/layout_experiments/2026-11-03/results.md."))
    doc.sub_text("(80,5% so với 81,2%)", "(80,5% so với 81,2% của P2', Bảng 5.14)")
    doc.sub_text("(c) P2 YOLO11s, (d) P3 YOLO + PhoBERT", "(c) P2' YOLO11s, (d) P3a YOLO11s + PhoBERT")
    doc.insert_after(doc.find("Với dữ liệu mới, mọi phương pháp học máy đều vượt bộ luật.", heading=False, contains=True), para(
        "Hai điều cần lưu ý khi đọc Bảng 5.14. Thứ nhất, khoảng tin cậy của Δ ở P2' và P3a chứa 0 nên chưa đủ bằng chứng để "
        "kết luận hai pipeline này hơn bộ luật, dù điểm trung bình cao hơn. Thứ hai, dữ liệu bố cục được chia theo CV chứ "
        "không theo mẫu thiết kế; vì ít nhất 115/290 CV dùng mẫu Canva, cùng một mẫu có thể xuất hiện ở cả train và test, nên "
        "các mô hình nhìn ảnh trang (YOLO, LayoutLMv3) có thể được lợi và kết quả trên CV có bố cục mới có thể thấp hơn. Với "
        "NER, dữ liệu đã được chia theo mẫu (Mục 4.3), và khoảng cách giữa tập test và tập CV thật cho thấy mức giảm có thể "
        "gặp khi bố cục thay đổi."))

    # --- figures redrawn at print size (scripts/plot_report_figures.py -> outputs/figures/report)
    figs = ROOT / "outputs/figures/report"
    for cap, png in [("Hình 4.1.", "hinh_4_1_phan_bo_nhan.png"), ("Hình 4.2.", "hinh_4_2_duong_cong_yolo.png"),
                     ("Hình 5.1.", "hinh_5_1_macro_f1_ci.png"), ("Hình 5.2.", "hinh_5_2_f1_theo_lop.png"),
                     ("Hình 5.4.", "hinh_5_4_heatmap_cv_jd.png")]:
        swap_figure(doc, media, cap, figs / png)
    doc.sub_text("loss huấn luyện, loss val và các độ đo trên tập val",
                 "loss hộp, loss phân lớp và mAP trên tập val (đường đậm: trung vị trượt 9 epoch; đường nhạt: giá trị từng "
                 "epoch; vạch đứt: epoch tốt nhất, 234)")
    doc.sub_text("F1 theo lớp trên tập test của bộ luật", "F1 theo lớp trên tập test (n = số dòng của lớp) của bộ luật")
    doc.sub_text("trên toàn bộ 295 CV", "trên toàn bộ kho CV")

    # --- 6.3 repository state (folder reorganised on 13/11/2026)
    doc.replace_par("Hiện trạng. Từ ngày 22/10/2026", para(
        "Hiện trạng. Thư mục dự án D:\\Final được sắp xếp lại ngày 13/11/2026; mọi lần di chuyển tệp được ghi trong "
        "_archive/2026-11-13/MOVES.md (ví dụ scripts/ml_backend.py nay là labelstudio/run_ml_backend.py, "
        "outputs/pdf_sections.jsonl nay ở outputs/sections/). Bản cũ của mã, cấu hình và trọng số không bị xóa mà chuyển vào "
        "_archive/<ngày>/. Hai hook của Claude Code (.claude/hooks/protect_data.py và no_root_files.py) chặn mọi thao tác sửa "
        "tự động vào CV/, PNG/, nhãn YOLO, split.json và tệp xuất Label Studio, và chặn tạo tệp rời ở thư mục gốc."))
    doc.sub_text("Đưa kho Git lên GitHub (private) và mời GVHD; .gitignore đã có sẵn.",
                 "Khởi tạo lại kho Git (loại CV/, outputs/, models/, experiments/ và _archive/ khỏi kho), đưa lên GitHub (private) và mời GVHD.")

    # --- chapter 7: conclusions follow the 9-class results; limitations and future work updated
    doc.replace_par("Khóa luận đã xây dựng một hệ thống trích xuất thông tin CV tiếng Việt bốn giai đoạn", para(
        "Khóa luận đã xây dựng một hệ thống trích xuất thông tin CV tiếng Việt bốn giai đoạn, từ đọc tài liệu đến bản ghi "
        "JSON và Markdown, cùng hai ứng dụng so khớp CV–JD và hỏi đáp RAG, bộ dữ liệu 290 CV có nhãn bố cục 9 lớp (2.170 hộp "
        "trên 289 CV) và nhãn NER 9 loại, và công cụ gán nhãn có học. Các kết quả chính:"))
    doc.replace_par("– Khảo sát dữ liệu cho thấy 98,8% trang có lớp văn bản", para(
        "– Khảo sát dữ liệu cho thấy 98,8% trang có lớp văn bản. Bộ luật đọc trực tiếp cấu trúc PDF không cần dữ liệu huấn "
        "luyện, chạy trên CPU và trong trình duyệt, đạt macro-F1 69,2% ở mức dòng trên bộ 9 lớp (độ chính xác theo từ "
        "85,9%); đây là nhánh mặc định khi không có GPU."))
    doc.replace_par("– So sánh có kiểm soát ba họ phương pháp trên cùng tập dòng", para(
        "– Trên bộ nhãn 9 lớp gán lại (tập test 29 CV), các mô hình học đều vượt bộ luật: thêm BiGRU (vẫn chạy trên CPU) đạt "
        "79,1% (+9,9 điểm, khoảng tin cậy không chứa 0), YOLO26n đạt 82,0% và YOLO11s kết hợp LayoutLMv3 đạt 84,5% (độ chính "
        "xác theo dòng 93,3%, +15,3 điểm). Mô hình chỉ đọc chữ (PhoBERT) quá khớp (val 88,8%, test 75,4%), nhất quán với "
        "nhận định của [6] rằng vị trí là tín hiệu chính (RQ1, RQ2). Ở vòng thí nghiệm đầu trên bộ 13 lớp, khi nhãn chưa nhất "
        "quán, bộ luật còn dẫn đầu (72,9%); việc kết quả đảo chiều sau khi gán nhãn lại cho thấy chất lượng nhãn quyết định "
        "lợi thế của mô hình học."))
    doc.replace_par("– Hệ thống có sản phẩm dùng được", para(
        "– Hệ thống có sản phẩm dùng được: ứng dụng web CV Hub có máy chủ (tải nhiều CV, xử lý nền, sửa và duyệt kết quả, "
        "sàng lọc theo JD, xuất CSV), web demo chạy cục bộ trong trình duyệt và demo Gradio; bộ tự điều hướng xử lý được PDF, "
        "DOCX và ảnh."))
    doc.replace_par("– Hai ứng dụng trên bản ghi chạy hoàn toàn cục bộ", para(
        "– Hai ứng dụng trên bản ghi chạy hoàn toàn cục bộ và được đánh giá ở mức thử nghiệm khả thi: so khớp JD đạt P@5 = "
        "0,72 và nDCG@5 = 0,85 với nhãn proxy theo chức danh (chưa có nhãn người chấm); RAG lai có bộ lọc đạt Recall@5 = 0,80 "
        "và MRR = 0,82 trên 424 câu hỏi tự sinh (RQ5)."))
    reach = "đạt" if f_real >= 76 else "chưa đạt"
    doc.replace_par("– Trên bộ nhãn 9 lớp gán lại, pipeline YOLO11s + LayoutLMv3", para(
        "– Đối chiếu với chỉ tiêu ở Mục 1.5: phát hiện section đạt độ chính xác theo từ 94,1% với P3b và 92,1% với P1' "
        f"(chỉ tiêu ≥ 85%: đạt); NER đạt F1 {vn(f_real)}% trên CV thật so với mốc ≈ 76 của bốn trường khó trong [1] ({reach}); "
        f"xử lý dưới 1 giây/CV trên CPU đạt với nhánh luật (trung bình {vn(t_tot, 2)} giây/CV, đã gồm NER), chưa đạt với P3b "
        "(khoảng 0,6 giây/trang trên GPU)."))
    doc.replace_par("– Tập test nhỏ (26 CV)", para(
        "– Tập test bố cục nhỏ (29 CV) và được chia theo CV chứ không theo mẫu thiết kế; vì ít nhất 115/290 CV dùng mẫu Canva, "
        "kết quả của các mô hình nhìn ảnh trang (YOLO, LayoutLMv3) có thể cao hơn trên CV có bố cục mới. P2 và P3b mới chạy "
        "một seed. Nhánh ảnh scan chưa có dữ liệu thật để đánh giá."))
    doc.replace_par("– So sánh YOLO v2 (huấn luyện từ đầu)", para(
        "– Chia dữ liệu bố cục theo nhóm mẫu (như đã làm với NER) rồi chạy lại P1, P1', P2 và P3b với 3 seed; báo kết quả "
        "riêng cho nhóm CV mẫu Canva và nhóm CV riêng; cải tiến luật cho PROJECT và JOB_TITLE."))
    doc.insert_after(doc.find("– Chấm nhãn mức độ phù hợp cho so khớp JD", heading=False), para(
        "– Dùng các bản sửa tay mà nhân sự lưu trong CV Hub làm nhãn chuẩn để đo độ chính xác đầu-cuối theo trường (họ tên, "
        "email, trường, công ty, số năm kinh nghiệm) trên CV thật."))

    # --- references (L8)
    doc.sub_text("Hanoi, Vietnam, 2023, pp. 153–158.", "Hanoi, Vietnam, 2023, pp. 1–6, doi: 10.1109/RIVF60135.2023.10471865.")
    doc.sub_text("M. Wei, Y. He, Q. Zhang,", "M. Wei, Y. He,")
    doc.sub_text("V. V. Nguyen, V. L. Pham, N. S. Vu, “Study of Information Extraction in Resume,” báo cáo kỹ thuật,",
                 "L. V. Pham, S. N. Vu, V. V. Nguyen, “Study of Information Extraction in Resume,” báo cáo kỹ thuật (chưa công bố),")
    doc.sub_text("Q. Ling, Y. Zhang, Y. Cui, et al.,", "Z. Ling, H. Zhang, J. Cui, Z. Wu, X. Sun, G. Li, X. He,")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC, help="v7, ideally passed through the docx skill's merge_runs.py")
    ap.add_argument("--dst", type=Path, default=DST)
    args = ap.parse_args()
    inputs = load_inputs()
    with zipfile.ZipFile(args.src) as z:
        doc = Doc(z.read("word/document.xml"))
        media = Media(z.read("word/_rels/document.xml.rels"))
        build(doc, inputs)
        build_review(doc, inputs, media)
        parts = {"word/document.xml": doc.tostring(),
                 "word/_rels/document.xml.rels": etree.tostring(media.rels, xml_declaration=True, encoding="UTF-8",
                                                                standalone=True)}
        parts.update(media.files)
        with zipfile.ZipFile(args.dst, "w", zipfile.ZIP_DEFLATED) as out:
            for item in z.infolist():
                if item.filename.endswith("/"):
                    continue
                out.writestr(item, parts.pop(item.filename, None) or z.read(item.filename))
            for name, data in parts.items():  # new media files
                out.writestr(name, data)
    print(f"-> {args.dst}")


if __name__ == "__main__":
    main()
