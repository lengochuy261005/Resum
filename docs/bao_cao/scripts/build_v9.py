"""Build report v9 from v8: consistency fixes (C3), reference fixes (C2), re-measured numbers, redrawn figures.

    python docs/bao_cao/scripts/build_v9.py
    powershell -ExecutionPolicy Bypass -File docs/bao_cao/scripts/update_fields.ps1 -Path docs/bao_cao/cu/Bao-cao-khoa-luan-trich-xuat-CV-v9.docx

Inputs (read only): Bao-cao-khoa-luan-trich-xuat-CV-v8.docx, data/processed/ner/v2/*.json, cvparse/sections.yaml,
experiments/ner/v2_phobert_crf_merged_s42/*_metrics.json, outputs/match_eval_20261206/*/eval.json, outputs/layout_experiments/
2026-11-03/results.md (numbers typed below), figures in outputs/figures/report_dataviz_20261206/.
Output: Bao-cao-khoa-luan-trich-xuat-CV-v9.docx (v8 is not modified). Helpers come from build_v8.py.
"""
from __future__ import annotations

import copy
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v8 import (ROOT, W, Doc, Media, caption, find_caption, frag, new_figure, para,  # noqa: E402
                      q, replace_table_after, swap_figure, table, vn)

SRC = ROOT / "docs/bao_cao/cu/Bao-cao-khoa-luan-trich-xuat-CV-v8.docx"
DST = ROOT / "docs/bao_cao/cu/Bao-cao-khoa-luan-trich-xuat-CV-v9.docx"
FIG = ROOT / "outputs/figures/report_dataviz_20261206"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
TYPES = ["PERSON", "ADDRESS", "JOB_TITLE", "ORG", "SCHOOL", "DEGREE", "MAJOR", "SKILL", "CERT"]


# ----------------------------------------------------------------------------- inputs
def load_inputs() -> dict:
    ents = {}
    for split in ("train", "test", "test_real"):
        c = Counter()
        for t in json.loads((ROOT / f"data/processed/ner/v2/{split}.json").read_text(encoding="utf-8")):
            for r in t["annotations"][0]["result"]:
                if r.get("from_name") == "label":
                    c[r["value"]["labels"][0]] += 1
        ents[split] = c
    total = sum(sum(c.values()) for c in ents.values())
    assert total == 4917, total  # B1 report: train 4.185, test 564, test_real 168
    kw = yaml.safe_load((ROOT / "cvparse/sections.yaml").read_text(encoding="utf-8"))["labels"]
    tk = {}
    for split in ("test", "test_real"):
        j = json.loads((ROOT / f"experiments/ner/v2_phobert_crf_merged_s42/{split}_metrics.json").read_text(encoding="utf-8"))
        per = [j[t]["f1"] for t in TYPES if t in j and j[t].get("support", 1) > 0]
        tk[split] = {"p": j["micro"]["precision"], "r": j["micro"]["recall"], "f1": j["micro"]["f1"],
                     "macro": sum(per) / len(per)}
    ev = {k: json.loads((ROOT / f"outputs/match_eval_20261206/fixed_{k}_jd10/eval.json").read_text(encoding="utf-8"))
          for k in ("weak", "tk")}
    return {"ents": ents, "kw": kw, "tk": tk, "ev": ev}


# ----------------------------------------------------------------------------- extra helpers
def p_style(doc: Doc, el) -> str:
    return doc.style(el) if el.tag == q("p") else ""


def sub_refs(doc: Doc, old: str, new: str) -> int:
    """Rename a figure/table reference in body text only (captions and TOC/list entries are Word fields)."""
    n = 0
    for p in doc.body.iter(q("p")):
        s = doc.style(p)
        if s == "Caption" or s.startswith("TOC") or s.replace(" ", "").startswith("TableofFigures"):
            continue
        for t in p.iter(q("t")):
            if t.text and old in t.text:
                n += t.text.count(old)
                t.text = t.text.replace(old, new)
    return n


def set_par_text(p, text: str) -> None:
    """Keep pPr and the first run's rPr, put `text` in a single run."""
    runs = [r for r in p if r.tag == q("r")]
    rpr = copy.deepcopy(runs[0].find(q("rPr"))) if runs and runs[0].find(q("rPr")) is not None else None
    for child in list(p):
        if child.tag != q("pPr"):
            p.remove(child)
    r = etree.SubElement(p, q("r"))
    if rpr is not None:
        r.append(rpr)
    t = etree.SubElement(r, q("t"))
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def replace_block(doc: Doc, first: str, last: str, lines: list[str]) -> None:
    """Replace consecutive paragraphs first..last (matched on stripped text) by clones of the first one."""
    kids = doc.children()
    norm = lambda el: doc.text(el).replace(chr(160), " ").strip()  # noqa: E731
    i = next(k for k, el in enumerate(kids) if el.tag == q("p") and norm(el) == first.strip())
    j = next(k for k in range(i, len(kids)) if kids[k].tag == q("p") and norm(kids[k]) == last.strip())
    proto = kids[i]
    for el in kids[i + 1: j + 1]:
        doc.body.remove(el)
    prev = proto
    for line in lines:
        p = copy.deepcopy(proto)
        set_par_text(p, line)
        prev.addnext(p)
        prev = p
    doc.body.remove(proto)


def clone_after(anchor, text: str):
    p = copy.deepcopy(anchor)
    set_par_text(p, text)
    anchor.addnext(p)
    return p


def table_after(doc: Doc, cap: str):
    tbl = find_caption(doc, cap).getnext()
    assert tbl.tag == q("tbl"), cap
    return tbl


def set_cell(tc, text: str) -> None:
    ps = tc.findall(q("p"))
    for extra in ps[1:]:
        tc.remove(extra)
    set_par_text(ps[0], text)


def add_row(tbl, cells: list[str], like: int = -1) -> None:
    trs = tbl.findall(q("tr"))
    tr = copy.deepcopy(trs[like])
    for tc, text in zip(tr.findall(q("tc")), cells, strict=True):
        set_cell(tc, text)
    trs[-1].addnext(tr)


def insert_after_el(el, xml: str) -> None:
    for new in reversed(frag(xml)):
        el.addnext(new)


def omml_formula() -> str:
    """s(R,J) = (1 − 0,5·n_miss/n_req)·(0,35 s_skill + 0,25 s_sem + 0,15 s_year + 0,10 s_title + 0,10 s_deg + 0,05 s_lang)"""
    font = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
    r = lambda t, plain=False: (f'<m:r>{"<m:rPr><m:sty m:val=\"p\"/></m:rPr>" if plain else ""}{font}'  # noqa: E731
                                f'<m:t xml:space="preserve">{t}</m:t></m:r>')
    sub = lambda b, s: (f'<m:sSub><m:sSubPr><m:ctrlPr>{font}</m:ctrlPr></m:sSubPr><m:e>{r(b)}</m:e>'  # noqa: E731
                        f'<m:sub>{r(s, True)}</m:sub></m:sSub>')
    terms = [("0,35", "skill"), ("0,25", "sem"), ("0,15", "year"), ("0,10", "title"), ("0,10", "deg"), ("0,05", "lang")]
    body = r("+", True).join(r(w + " ", True) + sub("s", n) for w, n in terms)
    frac = (f'<m:f><m:fPr><m:type m:val="lin"/><m:ctrlPr>{font}</m:ctrlPr></m:fPr><m:num>{sub("n", "miss")}</m:num>'
            f'<m:den>{sub("n", "req")}</m:den></m:f>')
    return (f'<m:oMath xmlns:m="{M}" xmlns:w="{W}">{r("s(R, J) = ")}{r("(1 − 0,5 · ", True)}{frac}{r(") · (", True)}'
            f'{body}{r(")", True)}</m:oMath>')


def set_formula(doc: Doc, contains: str) -> None:
    hits = [p for p in doc.children() if p.tag == q("p") and contains in doc.text(p) and p.find(f"{{{M}}}oMath") is not None]
    assert len(hits) == 1, len(hits)
    p = hits[0]
    old = p.find(f"{{{M}}}oMath")
    new = etree.fromstring(omml_formula())
    old.addprevious(new)
    p.remove(old)


def vn2(x: float) -> str:
    return vn(x, 2)


# ----------------------------------------------------------------------------- front matter, chapters 1-3
def front_and_intro(doc: Doc, I: dict) -> None:
    tk = I["tk"]
    doc.replace_par("Đề tài thu thập 290 CV (326 trang", para(
        "Đề tài thu thập 295 CV dạng PDF; trong khảo sát trên 290 CV đầu tiên, 98,8% số trang có lớp văn bản. Nhãn bố cục "
        "9 lớp được gán cho 289 CV (315 trang, 2.170 hộp). Trên tập kiểm thử 29 CV, các pipeline phát hiện section được so "
        "sánh ở mức dòng, kèm khoảng tin cậy bootstrap theo CV. Bộ luật đọc trực tiếp cấu trúc PDF (cỡ chữ, chữ đậm, tọa độ, "
        "từ điển tiêu đề song ngữ) không cần dữ liệu huấn luyện, chạy trên CPU và đạt macro-F1 69,2%; thêm bộ phân loại dòng "
        "BiGRU, vẫn chạy trên CPU, nâng lên 79,1% (77,3 ± 1,6 qua 3 seed); YOLO11s kết hợp LayoutLMv3 đạt 84,5% (độ chính xác "
        "theo dòng 93,3%), cao nhất trong các pipeline được báo cáo và hơn bộ luật 15,3 điểm. Mô hình chỉ đọc chữ (PhoBERT) quá "
        "khớp với tập huấn luyện, cho thấy thông tin bố cục quan trọng hơn nội dung chữ trong bài toán này."))
    doc.replace_par("Với giai đoạn NER, khóa luận thiết kế bộ nhãn 9 loại", para(
        "Với giai đoạn NER, khóa luận thiết kế bộ nhãn 9 loại thực thể cho miền tuyển dụng, tách các trường có định dạng cố "
        "định (email, số điện thoại, URL, ngày tháng) sang biểu thức chính quy, và huấn luyện mô hình PhoBERT-CRF có tiền tố "
        "tên section trên 290 CV (4.917 thực thể; 226 CV được mô hình ngôn ngữ lớn gán trước rồi người duyệt và sửa), chia "
        "theo mẫu thiết kế để tập kiểm thử không chứa mẫu đã gặp khi huấn luyện. Mô hình đạt F1 thực thể (strict) 88,8% trên "
        "36 CV kiểm thử và 70,2% trên 8 CV thật (trung bình 3 seed); mô hình đang triển khai (một lần chạy) đạt "
        f"{vn(100 * tk['test']['f1'])}% và {vn(100 * tk['test_real']['f1'])}%. Khóa luận cũng phát hiện và sửa lỗi vỡ âm tiết "
        "khi đọc PDF xuất từ các nền tảng tuyển dụng (“Ch ứ ng ch ỉ”). Hệ thống được đóng gói thành một lệnh trích xuất đầu "
        "cuối (0,18 giây/CV trên GPU RTX 3050 với PDF có lớp văn bản, đã gồm NER), ứng dụng web CV Hub cho bộ phận nhân sự "
        "(tải nhiều CV, xem và sửa kết quả, sàng lọc ứng viên theo JD với sáu yếu tố), một bản web chạy hoàn toàn trong trình "
        "duyệt và một ML backend cho Label Studio. Trên 10 JD mẫu với nhãn proxy, thay nhãn yếu bằng NER chưa cải thiện xếp "
        "hạng ứng viên một cách đo được."))
    doc.replace_par("Most Vietnamese résumés are built from online templates", para(
        "Most Vietnamese résumés are built from online templates with two-column layouts, colour blocks and bilingual "
        "headings. This thesis builds a four-stage pipeline (document reading, section detection, section-aware named entity "
        "recognition and JSON normalisation) plus two fully local applications: CV–job matching and retrieval-augmented "
        "question answering. With 289 CVs annotated with 9 layout classes (2,170 boxes), section-detection pipelines are "
        "compared line by line on a 29-CV test split with CV-level bootstrap intervals. A training-free PDF-structure rule "
        "parser reaches 69.2 macro-F1; adding a CPU BiGRU raises it to 79.1 (77.3 ± 1.6 over 3 seeds); YOLO11s with "
        "LayoutLMv3 refinement is the best reported pipeline at 84.5 (93.3% line accuracy, +15.3 over rules), while a "
        "text-only PhoBERT classifier overfits. A PhoBERT-CRF tagger with section prefixes, trained on 290 CVs (4,917 "
        "entities) split by template, reaches 88.8 strict entity F1 on held-out templates and 70.2 on real CVs (mean of 3 "
        f"seeds; deployed single run: {100 * tk['test']['f1']:.1f} and {100 * tk['test_real']['f1']:.1f}). An end-to-end "
        "command (0.18 s per CV on an RTX 3050 GPU), a web application for recruiters and an in-browser demo complete the "
        "system; on 10 sample job descriptions with proxy labels, NER-based records do not yet improve candidate ranking "
        "over weak-label records."))
    doc.body.remove(doc.find("(Mở file bằng Microsoft Word và chọn", heading=False))   # L10

    # --- chapter 1: findings preview (aer-introduction), numbers aligned with ch. 5
    doc.insert_after(doc.find("Các công trình gần đây theo hai hướng chính.", heading=False), para(
        "Khóa luận cho thấy ba kết quả chính. Thứ nhất, với CV có lớp văn bản, bộ luật đọc cấu trúc PDF không cần huấn luyện "
        "đã đưa đúng section cho 85,9% số từ (macro-F1 69,2% trên 9 lớp); thêm một bộ phân loại dòng BiGRU chạy trên CPU nâng "
        "macro-F1 lên 79,1%, còn YOLO11s kết hợp LayoutLMv3 đạt 84,5%, hơn bộ luật 15,3 điểm với khoảng tin cậy không chứa 0 "
        "(Mục 5.12). Thứ hai, mô hình PhoBERT-CRF đạt F1 thực thể 88,8% trên CV mẫu chưa gặp nhưng chỉ 70,2% trên CV thật "
        "(trung bình 3 seed); tầng CRF và tiền tố section không tạo khác biệt vượt mức dao động giữa các seed, và với chỉ 8 CV "
        "thật để đánh giá, khoảng cách 18,6 điểm cho thấy cần thêm dữ liệu CV thật trước khi so sánh kiến trúc (Mục 5.6). Thứ "
        "ba, hệ thống trích xuất một CV trong 0,18 giây trên GPU và đủ dùng cho kịch bản điền sẵn để nhân sự kiểm tra, nhưng "
        "chưa đủ để lọc ứng viên tự động; trong so khớp JD, thay nhãn yếu bằng NER chưa cho cải thiện đo được trên nhãn proxy "
        "(Mục 5.9, 5.10)."))
    doc.sub_text("(chiếm 322/326 trang dữ liệu)", "(322/326 trang trong khảo sát 290 PDF đầu tiên, Mục 2.3)")
    doc.sub_text("xếp hạng ứng viên theo điểm kết hợp ngữ nghĩa, kỹ năng, số năm kinh nghiệm và bậc học,",
                 "xếp hạng ứng viên theo sáu yếu tố (kỹ năng, ngữ nghĩa, số năm kinh nghiệm, chức danh, bậc học, ngoại ngữ),")
    doc.replace_par("2. Bộ dữ liệu 290 CV (326 trang)", para(
        "2. Bộ dữ liệu CV tiếng Việt: nhãn bố cục gán lại theo 9 lớp cho 289 CV (315 trang, 2.170 hộp) và nhãn NER 9 loại "
        "thực thể cho 290 CV (4.917 thực thể), chia theo CV và theo mẫu thiết kế với seed cố định."))
    doc.sub_text("thêm đặc trưng dòng (BiGRU, chạy trên CPU) đạt 79,1%; thêm vị trí và ảnh trang (YOLO11s + LayoutLMv3) đạt 84,5%;",
                 "thêm đặc trưng dòng (BiGRU, chạy trên CPU) đạt 79,1% (77,3 ± 1,6 qua 3 seed); thêm vị trí và ảnh trang "
                 "(YOLO11s + LayoutLMv3) đạt 84,5%, cao nhất trong các pipeline được báo cáo;")
    doc.sub_text("đạt F1 strict 88,8% trên tập test và 70,2% trên CV thật, kèm thí nghiệm",
                 "đạt F1 strict 88,8% trên tập test và 70,2% trên CV thật (trung bình 3 seed; mô hình triển khai một lần chạy: "
                 f"{vn(100 * tk['test']['f1'])}% và {vn(100 * tk['test_real']['f1'])}%), kèm thí nghiệm")


def chapters_2_3(doc: Doc, I: dict) -> None:
    doc.replace_par("1. Phát hiện section (phân đoạn bố cục)", para(
        "1. Phát hiện section (phân đoạn bố cục): gán cho mỗi dòng một nhãn yᵢ ∈ C, với C là tập 9 lớp {NAME, JOB_TITLE, "
        "CONTACT, SUMMARY, EDUCATION, EXPERIENCE, SKILLS, ACHIEVEMENT, OTHER}. Các dòng liên tiếp cùng nhãn tạo thành một "
        "section. Bộ 13 lớp và 11 lớp của các vòng thí nghiệm trước (Mục 4.2) được ánh xạ về tập này bằng LABEL_MERGE."))
    doc.sub_text("Đề tài dùng PhoBERT-base-v2 làm mô hình chính và XLM-R-base làm đối chứng.",
                 "Đề tài dùng PhoBERT-base (vinai/phobert-base, bản đầu, giấy phép MIT) làm bộ mã hóa. XLM-R chỉ được trình bày "
                 "làm cơ sở lý thuyết; đề tài chưa chạy XLM-R và để việc so sánh này cho hướng phát triển (Mục 7.3).")
    doc.sub_text("Bài đánh giá bằng nhận xét của chuyên viên nhân sự trên khoảng 1.000 CV tiếng Pháp–Anh nhưng không công bố số "
                 "liệu định lượng, và là bản preprint chưa bình duyệt.",
                 "Bài thử nghiệm trên một tập CV và JD thực tế thuộc nhiều ngành; phần tóm tắt chỉ mô tả kết quả ở mức định "
                 "tính, không có bộ dữ liệu hay giao thức đánh giá công khai để đối chiếu, và là bản preprint chưa bình duyệt.")
    doc.sub_text("(b) chính, (c) đối chứng", "(b); (c) để dành cho hướng phát triển")
    doc.sub_text("XLM-R tốt với văn bản trộn [1];", "XLM-R tốt với văn bản trộn [1] (chưa thử, Mục 7.3);")
    n_kw = sum(len(v) for v in I["kw"].values())
    doc.sub_text("khoảng 100 từ khóa cho 12 lớp", f"{n_kw} từ khóa cho {len(I['kw'])} lớp")
    doc.sub_text("Section dài hơn 256 subword được chia thành nhiều đoạn.",
                 "Section dài hơn 256 subword được chia thành nhiều đoạn. “Từ” ở đây là âm tiết hoặc dấu câu (biểu thức "
                 "\\w+|[^\\w\\s]): đề tài không chạy bộ tách từ tiếng Việt trước khi đưa vào PhoBERT, khác với cách PhoBERT "
                 "được tiền huấn luyện (Mục 7.3).")

    # --- 3.8: six factors + required-skill penalty (match/match.yaml)
    doc.replace_par("Theo yêu cầu của giảng viên hướng dẫn, hệ thống được mở rộng", para(
        "Theo yêu cầu của giảng viên hướng dẫn, hệ thống được mở rộng để xếp hạng ứng viên cho một JD. Mô-đun match/ dùng "
        "trực tiếp bản ghi đầu ra của giai đoạn 4, nên chất lượng so khớp phụ thuộc trực tiếp vào chất lượng trích xuất. Điểm "
        "phù hợp của CV R với JD J là tổng có trọng số của sáu yếu tố, mỗi yếu tố nằm trong [0, 1], nhân với hệ số phạt khi CV "
        "thiếu kỹ năng mà JD đánh dấu là bắt buộc (Hình 3.5):"))
    set_formula(doc, "(3.2)")
    doc.replace_par("độ tương đồng cosine giữa embedding của JD", para(
        "– s_sem (trọng số 0,25): độ tương đồng cosine giữa embedding của JD (tiền tố “query:”) và embedding hồ sơ CV (tiền "
        "tố “passage:”), tính bằng multilingual-e5-small [28] với mean pooling, rồi co giãn min–max trên tập CV đang được xếp "
        "hạng (CV gần nhất bằng 1, xa nhất bằng 0); embedding của các CV được lưu đệm."), contains=True)
    doc.replace_par("mức phủ kỹ năng, tức tỉ lệ kỹ năng", para(
        "– s_skill (0,35): mức phủ kỹ năng có trọng số, tức tổng trọng số các kỹ năng JD có trong CV chia cho tổng trọng số "
        "các kỹ năng của JD; kỹ năng quan trọng hoặc bắt buộc nặng gấp 3, kỹ năng mềm và kỹ năng “là lợi thế” nặng 0,5. Từ "
        "vựng kỹ năng gồm bộ phân loại kỹ năng (data/external/skills/taxonomy.yaml), từ điển chuẩn hóa của giai đoạn 4 và các cụm kỹ "
        "năng xuất hiện ở ít nhất 2 CV."), contains=True)
    doc.replace_par("mức đáp ứng số năm kinh nghiệm tối thiểu", para(
        "– s_year (0,15): min(1, số năm kinh nghiệm của CV / số năm tối thiểu trích từ JD); bằng 1 khi JD không nêu số năm."),
        contains=True)
    deg = doc.find("mức đáp ứng bậc học mà JD yêu cầu", heading=False, contains=True)
    doc.replace_par("mức đáp ứng bậc học mà JD yêu cầu", para(
        "– s_deg (0,10): bằng 1 nếu bậc học của CV đạt yêu cầu, 0,5 nếu thấp hơn một bậc, ngược lại bằng 0."), contains=True)
    for text in reversed([
            "– s_title (0,10): bằng 1 nếu chức danh của CV và của JD cùng một vị trí trong bộ phân loại, 0,6 nếu cùng ngành, "
            "ngược lại là độ trùng cặp từ giữa hai chức danh (bỏ các từ chung như “nhân viên”, “chuyên viên”).",
            "– s_lang (0,05): tỉ lệ ngoại ngữ mà JD yêu cầu có trong CV; bằng 1 khi JD không yêu cầu ngoại ngữ.",
            "– Hệ số phạt: nếu JD có n_req kỹ năng bắt buộc và CV thiếu n_miss kỹ năng trong số đó, điểm được nhân với "
            "1 − 0,5 · n_miss / n_req."]):
        clone_after(deg, text)
    doc.sub_text("Lệnh chạy: python -m match.jd --jd-dir data/external/jd_samples --top 5. Năm JD mẫu tự soạn nằm trong "
                 "data/external/jd_samples/: kỹ sư phần mềm, content marketing, graphic designer (tiếng Anh), chuyên viên tuyển dụng và "
                 "kế toán.",
                 "Lệnh chạy: python -m match.jd --jd-dir data/external/jd_samples --top 10. Mười JD mẫu tự soạn nằm trong "
                 "data/external/jd_samples/: kỹ sư phần mềm, content marketing, graphic designer (tiếng Anh), chuyên viên tuyển dụng, "
                 "kế toán, nhân viên kinh doanh, giáo viên tiếng Anh, chăm sóc khách hàng, quản lý dự án và hành chính văn "
                 "phòng. Bộ phận nhân sự có thể đổi trọng số cho từng JD (tham số --weights hoặc thanh trượt trên giao diện); "
                 "trọng số luôn được chuẩn hóa để tổng bằng 1.")


# ----------------------------------------------------------------------------- chapter 4
TREE = [
    "D:\\Final",
    "├── config.py            đường dẫn, CLASS_NAMES (9 lớp), LABEL_MERGE, RENDER_DPI=300, IMGSZ=1024, BEST_WEIGHTS, NER_WEIGHTS",
    "├── cvparse/             pipeline suy luận",
    "│   ├── doc_reader.py    PdfLine, PdfReader, DocxReader            (giai đoạn 1)",
    "│   ├── pdf_layout.py    SectionRules, SectionParser + sections.yaml (giai đoạn 2, hướng A)",
    "│   ├── layout.py, ocr.py, extract.py, postprocess.py             (giai đoạn 2, hướng B: YOLO + OCR)",
    "│   ├── regex_fields.py  EMAIL/PHONE/URL/DATE                      (giai đoạn 3b)",
    "│   ├── structure.py     CVExtractor, to_record -> JSON             (giai đoạn 4)",
    "│   └── pipeline.py, cli.py",
    "├── ner/                 data.py, model.py (TransformerCRF), train.py (NerTrainer), predict.py, metrics.py,",
    "│                        weak_label.py + weak_rules.yaml (gán nhãn yếu)",
    "├── match/               embed.py, jd.py, taxonomy.py, similar.py, match.yaml, metrics.py, evaluate.py",
    "├── rag/                 rag.py, evaluate.py",
    "├── data/                jd_samples/ (10 JD mẫu tự soạn), skills/taxonomy.yaml, labelstudio_exports/",
    "├── training/            labelstudio_to_yolo, split_dataset, merge_labels, train, evaluate (YOLO);",
    "│                        eval_pdf_rules, layout_lines, line_classifier, lm_lines (so sánh phương pháp)",
    "├── labelstudio/         make_config, preannotate, retrain, auto_retrain, run_ml_backend, ml_backend/",
    "├── scripts/             changename, check_duplicate, fix_broken_syllables, ner_eval, ner_summary, ner_error_analysis…",
    "├── app/                 server.py + web/ (CV Hub, FastAPI), demo_gradio.py",
    "├── web_demo/            demo trình duyệt (React + TypeScript)",
    "├── models/             v3/yolo11s_coco.pt (BEST_WEIGHTS), ner.pt (NER_WEIGHTS), merged/, line_classifier/, pretrained/",
    "├── data/processed/ner/v2/, data/processed/yolo/v3/   dữ liệu NER và bố cục của kết quả chính",
    "├── experiments/, outputs/          log huấn luyện và kết quả thí nghiệm",
    "├── .claude/hooks/       protect_data.py, no_root_files.py (chặn sửa dữ liệu gốc)",
    "└── _archive/<ngày>/     bản cũ đã thay thế, không xóa",
]


def chapter_4(doc: Doc, I: dict, media: Media) -> None:
    tk, ents = I["tk"], I["ents"]
    doc.sub_text("Bộ dữ liệu gồm 290 CV dạng PDF. [Mô tả nguồn thu thập: ví dụ CV do bạn bè/người quen đóng góp có đồng ý, CV "
                 "mẫu tải từ các trang tạo CV, CV tự tạo từ mẫu Canva… và cách xin phép sử dụng.]",
                 "Thư mục CV hiện có 295 CV dạng PDF (340 trang). CV_1 đến CV_252 được tạo từ các mẫu thiết kế trực tuyến "
                 "(Canva và các trang tạo CV); từ CV_253 trở đi là CV thật lấy từ các nền tảng tuyển dụng như TopCV (Mục 4.3). "
                 "[Cần bổ sung: cách xin phép sử dụng các CV thật.]")
    doc.insert_after(doc.find("Quyền riêng tư.", heading=False), para(
        "Đối chiếu các tập dữ liệu. Các con số trong báo cáo thuộc ba tập khác nhau. Khảo sát ở Mục 2.3 được làm trên 290 PDF "
        "đầu tiên (326 trang). Tập NER (Mục 4.3) gồm 290 CV: toàn bộ 295 PDF trừ CV_161 (CV tiếng Anh) và bốn CV chưa có nhãn "
        "NER (CV_193, CV_213, CV_224, CV_252). Tập bố cục 9 lớp (Mục 4.2) gồm 289 CV và 315 trang, là kết quả xuất của project "
        "gán lại sau khi loại các CV có ảnh lỗi. 284 CV có mặt ở cả hai tập; 5 CV chỉ có nhãn NER (CV_78, CV_164, CV_266, "
        "CV_278, CV_297) và 4 CV chỉ có nhãn bố cục (bốn CV nêu trên)."))
    doc.replace_par("Hình 4.1 cho thấy phân bố lớp mất cân bằng mạnh", para(
        "Hình 4.1 cho thấy phân bố hộp của bộ nhãn cuối cùng (9 lớp, data/processed/yolo/v3, mô tả ở cuối mục này): EDUCATION nhiều "
        "nhất với 360 hộp, sáu lớp NAME, EXPERIENCE, CONTACT, SKILLS, SUMMARY và JOB_TITLE có 248–309 hộp, trong khi ACHIEVEMENT "
        "chỉ có 122 và OTHER 50 hộp (4 hộp ở tập test). Ở bộ 13 lớp ban đầu, mất cân bằng còn nặng hơn: PROJECT chỉ có 11 hộp, "
        "REFERENCE 18 và CERTIFICATION 25, tập val không có hộp PROJECT nào. Đây là lý do khóa luận báo cáo macro-F1 bên cạnh "
        "độ chính xác: độ chính xác bị chi phối bởi các lớp lớn."))
    swap_figure(doc, media, "Hình 4.1.", FIG / "v3/hinh_4_1_phan_bo_nhan.png")
    doc.sub_text("Phân bố số hộp nhãn bố cục theo lớp và theo tập train/val/test",
                 "Phân bố số hộp nhãn bố cục theo lớp và theo tập train/val/test (bộ 9 lớp, 2.170 hộp)")

    # --- 4.3 NER data
    doc.sub_text("(31 CV, lấy từ", "(49 CV: 41 ở train, 8 ở test_real; lấy từ")
    doc.sub_text("Bảng 4.1 thống kê số thực thể.",
                 "Bảng 4.1 thống kê số thực thể, đếm theo span trong tệp nhãn (4.917 thực thể). Khi tạo dữ liệu huấn luyện, "
                 "ner/data.py loại thêm các thực thể vắt qua ranh giới section (tập test còn 562 thay vì 564), nên số đếm của "
                 "bộ đánh giá ở Chương 5 có thể lệch vài đơn vị.")
    rows = [[t] + [vn(ents[s][t], 0) for s in ("train", "test", "test_real")] + [vn(sum(ents[s][t] for s in ents), 0)]
            for t in TYPES]
    rows.append(["Tổng"] + [vn(sum(ents[s].values()), 0) for s in ("train", "test", "test_real")]
                + [vn(sum(sum(c.values()) for c in ents.values()), 0)])
    rows += [["Số CV (CV thật)", "246 (41)", "36 (0)", "8 (8)", "290 (49)"],
             ["Số section / số từ", "2.334 / 84.525", "312 / 10.573", "94 / 4.905", "2.740 / 100.003"]]
    replace_table_after(doc, "Bảng 4.1.", table(["Loại", "Train", "Test", "Test thật", "Tổng"], rows,
                                                 [2600, 1700, 1700, 1700, 1700], bold_rows={9}))
    doc.insert_after(doc.find("SKILL, JOB_TITLE và ORG chiếm 64% số thực thể", heading=False), para(
        "Kiểm tra rò rỉ sau khi chia (outputs/report_20261206/B1) xác nhận không CV nào nằm ở hai tập và không nhóm mẫu nào trải "
        "qua hai tập, nhưng phát hiện một cặp vượt ngưỡng: CV_249 (test) và CV_118 (train) có độ chứa shingle 0,656, nhiều "
        "khả năng cùng một người. Hai CV nằm ở hai nhóm khác nhau, có thể vì văn bản của CV_249 được làm sạch sau bước nhóm. "
        "Số liệu trong báo cáo giữ nguyên cách chia; ảnh hưởng của cặp này được ghi ở phần hạn chế (Mục 7.2)."))
    doc.sub_text("số thực thể giữ nguyên 4.910", "số thực thể giữ nguyên 4.917")

    # --- 4.5 code tree, Table 4.5 decimals
    replace_block(doc, "D:\\Final", "└── _archive/2026-10-22/ bản cũ đã thay thế (YOLO 12 lớp…), không xóa", TREE)
    doc.sub_text("models/finetune.pt rồi models/layout_yolo_v2.pt;",
                 "models/finetune.pt rồi BEST_WEIGHTS (hiện là models/v3/yolo11s_coco.pt);")
    doc.sub_text("thay vì YOLO v2.", "thay vì YOLO v2. Thư mục được sắp xếp lại lần nữa ngày 13/11/2026 (Mục 6.3); cây ở trên "
                 "là cấu trúc hiện tại.")
    for tc in table_after(doc, "Bảng 4.5.").iter(q("tc")):
        t = "".join(x.text or "" for x in tc.iter(q("t")))
        if re.fullmatch(r"\d{1,3}(,\d{3})+", t):
            set_cell(tc, t.replace(",", "."))
        elif re.fullmatch(r"\d+\.\d+", t):
            set_cell(tc, t.replace(".", ","))

    # --- 4.6 YOLO: v2 is history, BEST_WEIGHTS = v3 yolo11s_coco
    doc.replace_par("Mô hình YOLO11s được huấn luyện từ đầu", para(
        "Mô hình YOLO đầu tiên của đề tài (gọi là YOLO v2) là YOLO11s huấn luyện từ đầu (khởi tạo ngẫu nhiên từ yolo11s.yaml) "
        "trên bộ 13 lớp bằng lệnh python training\\train.py --mode scratch --batch 4. Các siêu tham số thực tế đọc từ "
        "experiments/cv_layout_yolo_v2/args.yaml được liệt kê ở Bảng 4.4; các lần tinh chỉnh về sau dùng lại phần tăng cường dữ liệu "
        "này. Tham số dòng lệnh của mỗi lần chạy được lưu trong train_args.json, kèm log train.log. YOLO v2 nay chỉ còn là mô "
        "hình lịch sử (models/layout_yolo_v2.pt); mô hình dùng trong pipeline (BEST_WEIGHTS trong config.py) là YOLO11s khởi "
        "tạo từ COCO trên bộ 9 lớp, mô tả ở cuối mục này."))
    doc.replace_par("Mô hình dùng trong báo cáo (gọi là YOLO v2)", para(
        "YOLO v2 được huấn luyện ngày 16/10/2026: chạy đủ 300 epoch trong 1,31 giờ; checkpoint tốt nhất ở epoch 234 với "
        "mAP@0,5 = 0,692 và mAP@0,5:0,95 = 0,510 trên tập val. Loss val đi ngang từ khoảng epoch 200 trong khi loss huấn luyện "
        "tiếp tục giảm, dấu hiệu quá khớp do dữ liệu nhỏ và huấn luyện từ đầu. Hình 4.2 là đường cong của mô hình cuối cùng, "
        "YOLO11s khởi tạo từ COCO trên bộ 9 lớp (experiments/v3_yolo11s_coco): mô hình chạy đủ 100 epoch (không kích hoạt dừng sớm "
        "với patience 30); checkpoint tốt nhất theo fitness của Ultralytics ở epoch 78, với mAP@0,5 = 0,817 và "
        "mAP@0,5:0,95 = 0,670 trên tập val; trên tập test mô hình đạt 0,879 và 0,718 (Bảng 5.13)."))
    swap_figure(doc, media, "Hình 4.2.", FIG / "v3/hinh_4_2_duong_cong_yolo.png")
    doc.sub_text("YOLO11s (YOLO v2): loss hộp", "YOLO11s khởi tạo từ COCO, bộ 9 lớp (mô hình dùng trong pipeline): loss hộp")
    doc.sub_text("(đường đậm: trung vị trượt 9 epoch; đường nhạt: giá trị từng epoch; vạch đứt: epoch tốt nhất, 234)",
                 "(đường đậm: đường làm mượt; đường nhạt: giá trị từng epoch; vạch đứt: epoch tốt nhất, 78)")
    doc.sub_text("mọi số liệu YOLO trong báo cáo này là của YOLO v2.",
                 "các số liệu YOLO trên bộ 13 lớp (Mục 5.3, 5.4) là của YOLO v2; số liệu trên bộ 11 lớp và 9 lớp là của các mô "
                 "hình tinh chỉnh mô tả dưới đây.")
    doc.sub_text("PhoBERT/XLM-R + CRF", "PhoBERT + CRF")
    doc.sub_text("(hantian/yolo-doclaynet, baseline từ nghiên cứu khác)", "(hantian/yolo-doclaynet, huấn luyện trên DocLayNet [25])")
    doc.sub_text("số liệu trong báo cáo lấy từ lần chạy ngày 16/10/2026 với trọng số YOLO v2.",
                 "số liệu ở bảng dưới lấy từ lần chạy ngày 16/10/2026 với trọng số YOLO v2 (bộ 13 lớp); lần chạy trên bộ 9 lớp "
                 "ngày 03/11/2026 dùng cùng lệnh với bốn trọng số trong models/v3/ (Phụ lục B).")

    # --- 4.8 NER training and the deployed model [TK]
    anchor = doc.find("python scripts/ner_summary.py --prefix v2_ --out outputs\\ner\\summary_20261206", heading=False)
    clone_after(anchor, "python -m ner.train ... --seed 42 --out experiments\\ner\\v2_phobert_crf_merged_s42   (mô hình triển khai [TK])")
    doc.sub_text("Mỗi lần chạy dừng sau 13,0 ± 1,7 epoch", "Với cấu hình đề xuất, mỗi lần chạy dừng sau 13,0 ± 1,7 epoch")
    doc.replace_par("F1 trên dev (84,0% với mô hình chính)", para(
        "F1 trên dev (84,0% với cấu hình đề xuất, trung bình 3 seed) thấp hơn F1 trên test vì dev chứa nhóm mẫu CV_57 gồm 7 CV "
        "có cách trình bày khác thường; vì dev chỉ dùng để chọn epoch nên điều này không ảnh hưởng tới đánh giá. Mô hình dùng "
        "trong pipeline (models/ner.pt, tức config.NER_WEIGHTS; ký hiệu [TK]) là lần chạy experiments\\ner\\v2_phobert_crf_merged_s42: "
        "cùng cấu hình đề xuất và seed 42, nhưng huấn luyện sau khi ner/data.py đổi tiền tố section sang nhãn đã gộp "
        "(CERTIFICATION, LANGUAGE → EDUCATION; PROJECT → EXPERIENCE; REFERENCE → OTHER), đúng với nhãn mà pipeline sinh ra lúc "
        f"suy luận. Epoch tốt nhất là 17; micro-F1 đạt {vn(100 * tk['test']['f1'])}% trên test và "
        f"{vn(100 * tk['test_real']['f1'])}% trên CV thật. Đây là một lần chạy duy nhất: lần chạy ablation cùng seed 42 với "
        "tiền tố cũ có epoch tốt nhất là 10, vì huấn luyện trên GPU không tất định. Vì vậy khóa luận dùng trung bình 3 seed "
        "(88,8% và 70,2%) cho mọi so sánh giữa các cấu hình, còn số của [TK] chỉ dùng cho phân tích lỗi, đo thời gian và demo. "
        "Ứng dụng CV Hub, demo Gradio, lệnh trích xuất đầu cuối và ML backend cùng đọc trọng số này."))

    # --- 4.10 demos
    doc.sub_text("từ ngày 22/10/2026 cả hai mặc định dùng YOLO v2",
                 "hiện cả hai mặc định dùng YOLO11s khởi tạo từ COCO trên bộ 9 lớp (BEST_WEIGHTS = models/v3/yolo11s_coco.pt)")
    doc.sub_text("theo bốn thành phần cùng trọng số với match.yaml (nội dung 0,45; kỹ năng 0,35; số năm kinh nghiệm 0,12; "
                 "bằng cấp 0,08)",
                 "theo sáu yếu tố cùng trọng số mặc định với match.yaml (kỹ năng 0,35; nội dung 0,25; số năm kinh nghiệm 0,15; "
                 "chức danh 0,10; bằng cấp 0,10; ngoại ngữ 0,05)")
    doc.sub_text("thành phần nội dung là độ trùng từ (từ đơn và cặp từ) giữa JD và các phần",
                 "yếu tố nội dung là cosine giữa vectơ đếm từ đơn và cặp từ của JD và của các phần")
    doc.sub_text("top 3 là CV_197, CV_282, CV_228", "CV xếp đầu là CV_197 (với cả bản ghi nhãn yếu lẫn bản ghi NER)")


# ----------------------------------------------------------------------------- chapter 5
def chapter_5(doc: Doc, I: dict, media: Media) -> None:
    tk, ev = I["tk"], I["ev"]
    # figure numbers after inserting three figures (5.3 NER, 5.4–5.5 nine classes) – before any new text is added
    assert sub_refs(doc, "Hình 5.4", "Hình 5.7") >= 1
    assert sub_refs(doc, "Hình 5.3", "Hình 5.6") >= 1

    # --- finding-first summary at the top of the chapter (aer-paper-body)
    h = doc.find("CHƯƠNG 5. ĐÁNH GIÁ KẾT QUẢ", heading=True)
    doc.insert_after(h, "".join(para(t) for t in [
        "Chương này trả lời năm câu hỏi nghiên cứu. Kết quả chính được nêu trước; các mục sau trình bày thiết kế đánh giá và "
        "bằng chứng. Mục 5.3, 5.4 và 5.11 là các vòng thí nghiệm trước trên bộ 13 và 11 lớp, được giữ lại để thấy tiến trình; "
        "kết luận về phát hiện section dựa trên bộ 9 lớp (Mục 5.12).",
        "– RQ1, RQ2 (Mục 5.12). Trên bộ 9 lớp, bộ luật đạt macro-F1 69,2% mà không cần huấn luyện. Thêm BiGRU nâng lên 79,1% "
        "(+9,9 điểm, khoảng tin cậy [+3,1; +15,3]; 77,3 ± 1,6 qua 3 seed), YOLO11s kết hợp LayoutLMv3 đạt 84,5% (+15,3 [+4,6; "
        "+24,0]). Mô hình chỉ đọc chữ (PhoBERT) đạt 88,8% trên val nhưng 75,4% trên test. Ở vòng 13 lớp, khi nhãn chưa nhất "
        "quán, bộ luật còn dẫn đầu.",
        "– RQ3 (Mục 5.6). PhoBERT-CRF đạt F1 88,8 ± 0,9% trên CV mẫu và 70,2 ± 2,3% trên CV thật; bỏ CRF hoặc bỏ tiền tố "
        f"section không làm thay đổi kết quả vượt mức dao động giữa các seed. Mô hình triển khai đạt {vn(100 * tk['test']['f1'])}% "
        f"và {vn(100 * tk['test_real']['f1'])}%; lỗi chủ yếu của nó là thực thể thừa.",
        "– RQ4 (Mục 5.7, 5.9). 85,9–94,1% số từ được đưa đúng section tùy pipeline; lệnh đầu cuối chạy 0,18 giây/CV trên "
        "GPU. Mức này đủ cho kịch bản điền sẵn để nhân sự kiểm tra, chưa đủ để lọc ứng viên tự động.",
        f"– RQ5 (Mục 5.10). Trên 10 JD với nhãn proxy, bản ghi NER cho P@5 = {vn2(ev['tk']['variants']['full']['P@5'])} so với "
        f"{vn2(ev['weak']['variants']['full']['P@5'])} của bản ghi nhãn yếu trên cùng 289 CV: chưa có cải thiện đo được. "
        "RAG lai có bộ lọc đạt Recall@5 = 0,80."]))

    # --- 5.1, 5.2, 5.4.1, 5.5 small fixes
    doc.sub_text("1,398 dòng có nhãn ở tập test và 1,213 dòng ở val",
                 "1.398 dòng có nhãn ở tập test và 1.213 dòng ở val (vòng 13 lớp; bộ 9 lớp có 1.566 dòng ở tập test)")
    doc.sub_text("và đủ 13 lớp.", "và đủ các lớp của từng bộ nhãn.")
    doc.sub_text("[Nếu có thời gian: bổ sung một tập kiểm thử ngoài gồm 20–30 CV thật mới thu thập, không phải mẫu Canva, để đo "
                 "khả năng tổng quát hóa.]",
                 "Các nguyên tắc trên áp dụng cho cả bộ nhãn 9 lớp gán lại (tập test 29 CV/31 trang, tập val 29 CV/30 trang). "
                 "Tuy nhiên dữ liệu bố cục được chia theo CV chứ không theo mẫu thiết kế: kiểm tra sau cho thấy 6/29 CV test "
                 "và 9/29 CV val của bộ 9 lớp có CV cùng mẫu nằm trong tập train (Mục 7.2).")
    doc.insert_after(doc.find("5.2. Độ đo và ý nghĩa", heading=True), para(
        "Bảng 5.1 liệt kê các độ đo dùng trong chương này, đại lượng mỗi độ đo phản ánh và lý do chọn."))
    doc.sub_text("Macro-F1 (13 lớp)", "Macro-F1")
    set_par_text(doc.find("Kết quả theo từng lớp", heading=True), "5.4.1. Kết quả theo từng lớp")
    doc.sub_text("khi dòng tiêu đề được gán nhãn section của nó (Bảng 5.4)", "khi dòng tiêu đề được gán nhãn section của nó (Bảng 5.3)")

    # --- 5.6 NER
    doc.replace_par("Mọi số liệu là F1 strict theo thực thể", para(
        "Mọi số liệu là F1 strict theo thực thể (đúng cả biên lẫn loại, như seqeval), trên hai tập độc lập: test gồm 36 CV mẫu "
        "thuộc các nhóm mẫu không có trong train, và test_real gồm 8 CV thật. Tệp nhãn có 564 và 168 thực thể (Bảng 4.1); bộ "
        "đánh giá đếm 562 và 169, vì hai thực thể vắt qua ranh giới section bị loại và, nhiều khả năng, một thực thể JOB_TITLE "
        "bị tách đôi khi chia đoạn 256 subword. So sánh giữa các cấu hình dùng trung bình ± độ lệch chuẩn qua 3 seed (42, 1, 2); "
        "dòng cuối của Bảng 5.5 là mô hình triển khai [TK] (một lần chạy, Mục 4.8). Mọi mô hình huấn luyện trên data/processed/ner/v2 "
        "(Mục 4.3). Bảng 5.5 cho kết quả chung, Bảng 5.6 và Hình 5.3 cho kết quả theo loại thực thể."))
    t, r = tk["test"], tk["test_real"]
    add_row(table_after(doc, "Bảng 5.5."), ["Mô hình triển khai [TK] (1 lần chạy)", vn(100 * t["p"]), vn(100 * t["r"]),
                                            vn(100 * t["f1"]), vn(100 * t["macro"]), vn(100 * r["f1"]), vn(100 * r["macro"])])
    tbl = table_after(doc, "Bảng 5.6.")
    insert_after_el(tbl, new_figure(doc, media, "Hình 5.1.", FIG / "b4_fig1_f1_theo_thuc_the.png", "image_v9_ner.png", 9201)
                    + caption(5, "F1 theo loại thực thể trên tập test và tập CV thật: trung bình 3 seed (± độ lệch chuẩn) của "
                              "ba cấu hình và mô hình triển khai [TK]", kind="Hình"))
    doc.sub_text("8 CV và 169 thực thể", "8 CV và 168 thực thể")
    doc.sub_text("nên các số trên test_real cần được hiểu là ước lượng thô.",
                 "nên các số trên test_real cần được hiểu là ước lượng thô. Mô hình triển khai [TK] đạt "
                 f"{vn(100 * t['f1'])}% trên test và {vn(100 * r['f1'])}% trên CV thật (khoảng tin cậy bootstrap 95% theo CV: "
                 "[86,8; 92,8] và [69,4; 78,4]); trên CV thật nó cao hơn trung bình 3 seed chủ yếu ở ORG và SKILL, còn CERT vẫn "
                 "thấp nhất (Hình 5.3).")
    doc.replace_par("Đóng góp của CRF.", para(
        "Đóng góp của CRF. So với mô hình đề xuất, bỏ CRF (softmax từng token) làm micro-F1 giảm 0,4 điểm trên test (88,8 → "
        "88,4) nhưng tăng 0,3 điểm trên CV thật (70,2 → 70,6), còn macro-F1 trên CV thật giảm 2,2 điểm (70,0 → 67,8). Các "
        "chênh lệch này nằm trong độ lệch chuẩn giữa các seed, nên trên dữ liệu hiện tại CRF không cho cải thiện rõ rệt. CRF "
        "vẫn được giữ vì bảo đảm chuỗi BIO hợp lệ (không có I- đứng sau O) và không làm chậm suy luận đáng kể; lợi ích với "
        "thực thể dài mà [19] báo cáo có thể cần tập dữ liệu lớn hơn mới đo được."))
    doc.sub_text("thay đổi micro-F1 +1,7 điểm trên test và −0,9 điểm trên CV thật.",
                 "thay đổi micro-F1 +1,7 điểm trên test và −0,9 điểm trên CV thật (bootstrap ghép cặp theo CV trên trung bình 3 "
                 "seed: +1,7 [−0,2; +3,6], p = 0,07 trên test; −0,9 [−7,8; +3,7], p = 0,75 trên CV thật).")
    doc.replace_par("Phân tích lỗi. scripts/ner_error_analysis.py", para(
        "Phân tích lỗi. scripts/ner_error_analysis.py chia mỗi lỗi của mô hình triển khai [TK] vào một nhóm. Trên test_real, "
        "mô hình đúng 136 thực thể; lỗi gồm 41 thực thể thừa, 15 lệch biên, 11 bỏ sót và 6 sai loại (trên test: 522 đúng; 37 "
        "thừa, 29 lệch biên, 6 bỏ sót, 5 sai loại). So với mô hình seed 1 dùng ở bản báo cáo trước (122 đúng; 26 thừa, 23 lệch "
        f"biên, 17 bỏ sót trên test_real), [TK] bắt được nhiều thực thể hơn và ít lệch biên hơn nhưng sinh nhiều thực thể thừa "
        f"hơn: độ phủ trên CV thật cao ({vn(100 * r['r'])}%) còn độ chính xác thấp ({vn(100 * r['p'])}%). Các nhóm lỗi định "
        "tính quan sát được ở lần phân tích trước: lệch biên thường là thiếu hoặc thừa từ đầu (“Nhân viên chăm sóc khách hàng” "
        "chỉ bắt được “viên chăm sóc khách hàng”) hoặc gộp hai dòng liền nhau; một phần thực thể “thừa” thực chất là nhãn chưa "
        "nhất quán (Word, Excel, PowerPoint được gán SKILL ở CV này nhưng bỏ trống ở CV khác); nhầm loại trên test chủ yếu là "
        "ORG bị gán thành JOB_TITLE, trên CV thật là tên tổ chức cấp chứng chỉ bị gộp vào CERT."))
    doc.sub_text("Mô hình đầu tiên huấn luyện trên data/processed/ner/v1 (chưa sửa)",
                 "Mô hình đầu tiên huấn luyện trên data/processed/ner/v1 (chưa sửa; run phobert_crf_merged_20261206)")

    # --- 5.7 timing (9-class pipelines, remeasured end-to-end; CPU left to re-measure)
    replace_table_after(doc, "Bảng 5.7.", table(["Thành phần", "Thời gian", "Ghi chú"], [
        ["P1. Bộ luật (đọc PDF + gán nhãn)", "37 ms/trang", "CPU, tập test bộ 9 lớp (03/11/2026)"],
        ["P1'. Luật + BiGRU", "44 ms/trang", "CPU"],
        ["P2'. YOLO11s chiếu hộp lên dòng", "96 ms/trang", "GPU RTX 3050; ảnh trang có sẵn, chưa tính render PDF → ảnh"],
        ["P3b. YOLO11s + LayoutLMv3", "612 ms/trang", "GPU RTX 3050; chưa tính render"],
        ["Bộ luật cho DOCX", "13–24 ms/CV", "3 DOCX tự tạo (Mục 3.2.1)"],
        ["Trích xuất đầu cuối (đọc, section, NER [TK], chuẩn hóa)", "0,18 s/CV (trung vị 0,14; chậm nhất 0,63)",
         "GPU RTX 3050, 44 CV của hai tập test NER; đọc + section 0,07 s, NER 0,11 s"],
        ["Trích xuất đầu cuối trên CPU", "cần đo lại", "Lần đo ngày 06/12/2026 bị nhiễu do máy đang chạy tải khác"],
        ["Nhánh ảnh scan (YOLO + OCR)", "≈ 25 s/trang", "CPU; ước lượng khi chạy thử, chưa có log đo có hệ thống"],
        ["Huấn luyện YOLO11s (bộ 9 lớp)", "18–24 phút", "GPU RTX 3050 Laptop (4 GB), tối đa 100 epoch"],
        ["Huấn luyện PhoBERT-CRF", "15–25 phút/lần chạy", "GPU RTX 3050, fp16"],
        ["Huấn luyện BiGRU", "≈ 4 phút / 40 epoch", "CPU 4 nhân"]], [3300, 2300, 3400]))
    doc.replace_par("Với CV trung bình 1,1 trang", para(
        "Bảng 5.7 tổng hợp thời gian của các thành phần. Với CV trung bình 1,1 trang, bước đọc và tách section bằng luật mất "
        "khoảng 40 ms/CV trên CPU; toàn bộ lệnh trích xuất kèm NER mất 0,18 giây/CV trên GPU. Số đo trên CPU khi viết bản này "
        "(máy cùng lúc chạy máy chủ CV Hub, trình duyệt và Word) chưa đủ tin cậy nên được để trống và sẽ được đo lại khi máy "
        "rảnh. Lỗi đơn vị thời gian của YOLO trong line_classifier.py (đo bằng giây nhưng ghi ms) đã được sửa ngày 16/10/2026."))

    # --- 5.8 pros/cons on the 9-class results
    doc.insert_after(doc.find("5.8. Ưu điểm và nhược điểm", heading=True), para(
        "Bảng 5.8 tóm tắt ưu và nhược điểm của các pipeline trên bộ nhãn 9 lớp."))
    replace_table_after(doc, "Bảng 5.8.", table(["Phương pháp", "Ưu điểm", "Nhược điểm"], [
        ["Luật cấu trúc PDF (P1)", "Không cần dữ liệu huấn luyện; giải thích được từng quyết định; nhanh (37 ms/trang), chạy "
         "trên CPU và trong trình duyệt; sửa bằng cách thêm từ khóa",
         "Macro-F1 69,2%, thấp hơn các mô hình học 10–15 điểm; phụ thuộc từ điển; sai dây chuyền khi bỏ sót một tiêu đề; "
         "không dùng được cho ảnh scan"],
        ["Luật + BiGRU (P1')", "Hơn luật 9,9 điểm macro-F1 (khoảng tin cậy không chứa 0); vẫn chạy trên CPU, khoảng 56 nghìn "
         "tham số, không cần render trang", "Cần nhãn tay; dao động theo seed (77,3 ± 1,6); lớp OTHER vẫn yếu"],
        ["YOLO (P2, P2')", "Không cần lớp văn bản nên dùng được cho ảnh scan; học được tín hiệu thị giác; tốt ở NAME, SKILLS, "
         "JOB_TITLE", "Cần nhãn hộp, GPU và bước render ảnh; khoảng tin cậy rộng (của P2' chứa 0); có thể được lợi từ mẫu "
         "trùng giữa train và test"],
        ["YOLO + LayoutLMv3 (P3b)", "Macro-F1 84,5% và độ chính xác theo dòng 93,3%, cao nhất trong các pipeline được báo cáo",
         "Chậm nhất (612 ms/trang trên GPU); 125 triệu tham số; hộp sau tinh chỉnh kém khớp nhãn tay hơn (F1 hộp 73,8 so với "
         "83,3)"]], [2000, 3500, 3500]))

    # --- 5.9 readiness
    doc.replace_par("Dạng sản phẩm.", para(
        "Dạng sản phẩm. Hệ thống có bốn giao diện dùng được (Mục 4.10): ứng dụng web CV Hub có máy chủ FastAPI cho bộ phận "
        "nhân sự (tải nhiều CV, xử lý nền, sửa và duyệt kết quả, sàng lọc theo JD, xuất CSV/JSONL), web demo một tệp HTML chạy "
        "hoàn toàn trong trình duyệt, demo Gradio và công cụ gán nhãn có gợi ý tự học. CV Hub chưa có đăng nhập và phân quyền "
        "nên chỉ nên chạy trên máy cục bộ (127.0.0.1); chưa có ứng dụng di động."))
    doc.replace_par("Độ chính xác so với yêu cầu thực tế.", para(
        "Độ chính xác so với yêu cầu thực tế. Với phát hiện section trên bộ 9 lớp, 85,9% số từ được đưa đúng section với bộ "
        "luật, 92,1% với P1' và 94,1% với P3b (Bảng 5.14). Mức này đủ cho kịch bản hỗ trợ – hệ thống điền sẵn, nhân sự kiểm "
        "tra và sửa trên giao diện – nhưng chưa đủ cho kịch bản tự động hoàn toàn như lọc ứng viên không qua người: so với mức "
        "tham chiếu 94–99% của [1] và F1 0,96 của các hệ thống công nghiệp [7], vẫn còn khoảng cách. Các trường liên hệ trích "
        "bằng regex có độ chính xác cao và dùng được ngay. Mô hình NER đạt F1 88,8% trên CV mẫu và 70,2% trên CV thật (trung "
        "bình 3 seed): đủ để điền sẵn họ tên, trường, công ty, vị trí và kỹ năng cho nhân sự kiểm tra, nhưng chưa đủ để lọc "
        "tự động. Lệnh trích xuất đầu cuối (python -m cvparse.structure) với mô hình [TK] chạy trên 44 CV của hai tập test NER "
        "hết trung bình 0,18 giây/CV trên GPU RTX 3050 (đọc và tách section 0,07 giây, NER 0,11 giây, chậm nhất 0,63 giây), "
        "tìm được họ tên ở 44/44 CV, email ở 40/44 và số điện thoại ở 37/44; số đo trên CPU sẽ được đo lại (Mục 5.7). Nhánh "
        "ảnh scan (YOLO + OCR) chậm hơn nhiều, khoảng 25 giây/trang trên CPU."))
    doc.sub_text("(hiện chỉ 31 CV)", "(hiện có 49 CV thật, trong đó chỉ 8 CV dùng để đánh giá)")

    # --- 5.10 matching: 6 factors, 10 JDs, weak vs [TK] on a fixed pool and fixed labels
    doc.replace_par("So khớp JD. Với 5 JD mẫu", para(
        "So khớp JD. Điểm so khớp dùng công thức sáu yếu tố (3.2) trên 10 JD mẫu. Nhãn proxy coi một CV là liên quan nếu chức "
        "danh của CV chứa từ khóa của JD (2–46 CV liên quan mỗi JD). Nhãn này có hai thiên lệch đã biết. Thứ nhất, nó được "
        "dựng từ chính chức danh mà yếu tố s_title dùng, nên các biến thể có s_title được lợi (đánh dấu † trong Bảng 5.9). Thứ "
        "hai, nếu lấy chức danh từ bản ghi đang được đánh giá thì đổi bộ trích xuất cũng làm đổi luôn tập CV liên quan (JD "
        "content marketing có 61 CV liên quan theo bản ghi NER nhưng 46 theo bản ghi nhãn yếu). Vì vậy Bảng 5.9 so sánh hai bộ "
        "bản ghi trong cùng điều kiện: cùng 289 CV có ở cả hai bộ, cùng nhãn proxy lấy từ chức danh của bản ghi nhãn yếu."))
    names = [("bm25", "BM25 (đường cơ sở từ vựng)"), ("semantic_only", "Chỉ ngữ nghĩa (s_sem)"),
             ("skills_only", "Chỉ kỹ năng (s_skill)"), ("semantic+skills", "Ngữ nghĩa 0,55 + kỹ năng 0,45"),
             ("factors_no_semantic", "Năm yếu tố, bỏ s_sem †"), ("full", "Đầy đủ, công thức (3.2) †")]
    rows = [[lab] + [vn2(ev[k]["variants"][v][m]) for k in ("weak", "tk") for m in ("P@5", "nDCG@5", "MRR")]
            for v, lab in names]
    replace_table_after(doc, "Bảng 5.9.", table(
        ["Biến thể", "Nhãn yếu P@5", "Nhãn yếu nDCG@5", "Nhãn yếu MRR", "NER [TK] P@5", "NER [TK] nDCG@5", "NER [TK] MRR"],
        rows, [2400, 1100, 1100, 1100, 1100, 1100, 1100], bold_rows={5}))
    doc.sub_text("Kết quả so khớp CV–JD với nhãn proxy (trung bình 5 JD)",
                 "Kết quả so khớp CV–JD với nhãn proxy: bản ghi nhãn yếu và bản ghi NER [TK] (trung bình 10 JD, cùng 289 CV, "
                 "cùng nhãn; † = biến thể có yếu tố chức danh, được lợi từ cách dựng nhãn)")
    w, k = ev["weak"]["variants"], ev["tk"]["variants"]
    doc.replace_par("Thành phần ngữ nghĩa đóng góp nhiều hơn", para(
        f"Kết quả chính là chưa thấy NER cải thiện xếp hạng: với công thức đầy đủ, bản ghi NER [TK] đạt P@5 = "
        f"{vn2(k['full']['P@5'])} và nDCG@5 = {vn2(k['full']['nDCG@5'])}, so với {vn2(w['full']['P@5'])} và "
        f"{vn2(w['full']['nDCG@5'])} của bản ghi nhãn yếu, tức kém 2 trên 50 vị trí top-5. Hai biến thể không dùng chức danh "
        f"gần như bằng nhau (chỉ kỹ năng {vn2(k['skills_only']['P@5'])} so với {vn2(w['skills_only']['P@5'])}; chỉ ngữ nghĩa "
        f"{vn2(k['semantic_only']['P@5'])} so với {vn2(w['semantic_only']['P@5'])}), nên phần chênh của công thức đầy đủ nhiều "
        "khả năng đến từ yếu tố chức danh, vốn thiên về bản ghi nhãn yếu vì nhãn được dựng từ chức danh của chính bản ghi đó. "
        "Nếu để mỗi bộ bản ghi tự sinh nhãn proxy từ chức danh của mình (295 CV với NER), công thức đầy đủ đạt P@5 = 0,76 và "
        "nDCG@5 = 0,85 với NER, 0,74 và 0,83 với nhãn yếu; chênh lệch theo cả hai chiều đều nằm trong mức nhiễu của 10 JD. "
        "Trong mọi điều kiện, thành phần ngữ nghĩa mạnh hơn thành phần kỹ năng (P@5 0,68–0,70 so với 0,44), trả lời một phần "
        "RQ5; một lý do là danh sách kỹ năng của cả hai bộ bản ghi còn nhiễu. Để có kết luận chắc chắn cần chấm tay mức độ "
        "phù hợp: python -m match.evaluate --make-template 20 tạo tệp top-20 mỗi JD để gán nhãn 0/1/2, rồi chạy lại với "
        "--labels. Về định tính, với JD Graphic Designer, CV xếp đầu với cả hai bộ bản ghi là CV_197; Hình 5.7 tách điểm của "
        "10 CV đầu theo sáu yếu tố."))

    # --- 5.12 nine classes: word accuracy column, selection note, figures
    rows = [["P1. Luật", "Lớp văn bản + sections.yaml", "74,8", "69,2 [60,9; 81,5]", "82,4", "85,9", "—", "37"],
            ["P1'. Luật + BiGRU (lai)", "Luật, thay bằng BiGRU khi p ≥ 0,5", "86,7", "79,1 [71,5; 88,3]", "86,8", "92,1",
             "+9,9 [+3,1; +15,3]", "44"],
            ["P2. YOLO26n", "Chiếu hộp YOLO26n lên dòng", "70,4", "82,0 [74,1; 91,9]", "87,9", "89,7", "+12,8 [+2,7; +22,2]", "73"],
            ["P2'. YOLO11s", "Chiếu hộp YOLO11s lên dòng", "70,9", "81,2 [74,3; 89,7]", "88,6", "91,6", "+12,0 [−1,9; +23,7]", "96"],
            ["P3a. YOLO + PhoBERT", "YOLO11s, hộp tinh chỉnh theo PhoBERT", "90,4", "80,5 [71,6; 86,7]", "83,5", "85,9",
             "+11,3 [−1,2; +21,2]", "163"],
            ["P3b. YOLO + LayoutLMv3", "YOLO11s, hộp tinh chỉnh theo LayoutLMv3", "84,8", "84,5 [76,8; 92,0]", "93,3", "94,1",
             "+15,3 [+4,6; +24,0]", "612"]]
    replace_table_after(doc, "Bảng 5.14.", table(
        ["Pipeline", "Thành phần", "Val", "Test macro-F1 [CI 95%]", "Acc. dòng", "Acc. từ",
         "Δ so với luật [CI 95%]", "ms"], rows, [1450, 1850, 650, 1550, 750, 700, 1550, 650], bold_rows={5}))
    doc.sub_text("Nguồn: outputs/layout_experiments/2026-11-03/results.md.",
                 "Nguồn: outputs/layout_experiments/2026-11-03/results.md. Cột Val là macro-F1 trên tập val; Acc. dòng và Acc. từ là độ chính xác theo dòng và theo từ trên tập test; ms là mili giây/trang. P1' là lần chạy seed 42; qua 3 seed (42, 43, 44), "
                 "macro-F1 test của P1' là 77,3 ± 1,6. Bộ phát hiện của P2', P3a và P3b là YOLO11s khởi tạo từ COCO, mô hình có "
                 "mAP cao nhất trong Bảng 5.13, tức được chọn trên chính tập test; nếu chọn theo macro-F1 trên val, tổ hợp "
                 "LayoutLMv3 với bộ phát hiện khởi tạo từ YOLO v2 hoặc DocLayNet (val 86,0) đạt 84,8 và 84,7 trên test. Vì vậy "
                 "84,5% là kết quả cao nhất trong các pipeline được báo cáo, không phải trong mọi tổ hợp đã thử.")
    doc.sub_text("cùng một mẫu có thể xuất hiện ở cả train và test,",
                 "cùng một mẫu có thể xuất hiện ở cả train và test (kiểm tra theo nhóm mẫu của NER: 6/29 CV test và 9/29 CV val "
                 "có CV cùng mẫu trong tập train),")
    anchor = doc.find("Hai điều cần lưu ý khi đọc Bảng 5.14.", heading=False)
    insert_after_el(anchor, para(
        "Hình 5.4 trực quan hóa macro-F1 và khoảng tin cậy của các pipeline và bộ phân loại dòng trên bộ 9 lớp; Hình 5.5 cho "
        "F1 theo lớp của bốn pipeline chính. OTHER (17 dòng ở tập test) là lớp yếu nhất của mọi pipeline (25,0–45,5%), tiếp "
        "theo là ACHIEVEMENT; so với bộ luật, P3b cải thiện rõ nhất ở EDUCATION (80,9 → 93,3) và JOB_TITLE (50,0 → 83,9), còn "
        "YOLO11s thuần tốt nhất ở NAME, SKILLS và JOB_TITLE.")
        + new_figure(doc, media, "Hình 5.1.", FIG / "v3/hinh_5_1_macro_f1_ci.png", "image_v9_l9a.png", 9202)
        + caption(5, "Macro-F1 theo dòng và khoảng tin cậy bootstrap 95% của các phương pháp trên tập val và test, bộ nhãn 9 lớp",
                  kind="Hình")
        + new_figure(doc, media, "Hình 5.1.", FIG / "v3/hinh_5_2_f1_theo_lop.png", "image_v9_l9b.png", 9203)
        + caption(5, "F1 theo lớp trên tập test (n = số dòng của lớp) của P1, P1', P2' và P3b, bộ nhãn 9 lớp; số đậm là giá trị "
                  "cao nhất của hàng", kind="Hình"))
    doc.sub_text("Khởi tạo từ DocLayNet, bộ dữ liệu bố cục tài liệu tiếng Anh,",
                 "Khởi tạo từ DocLayNet [25], bộ dữ liệu bố cục tài liệu tiếng Anh,")

    # 13-class figures (5.1, 5.2) keep their 13-class source, redrawn with the dataviz palette
    swap_figure(doc, media, "Hình 5.1.", FIG / "hinh_5_1_macro_f1_ci.png")
    swap_figure(doc, media, "Hình 5.2.", FIG / "hinh_5_2_f1_theo_lop.png")
    # old heatmap (4-factor scores) -> six-factor components for one JD on [TK] records
    swap_figure(doc, media, "Hình 5.4.", FIG / "v3_tk/thanh_phan_diem_jd_03_graphic_designer.png")
    doc.sub_text("Điểm khớp CV–JD của các CV tốt nhất với năm JD mẫu (match/jd.py, embedding E5)",
                 "Thành phần điểm (sáu yếu tố) của 10 CV xếp đầu cho JD Graphic Designer, bản ghi NER [TK]")
    doc.replace_par("trực quan hóa độ tương đồng CV–JD", para(
        "Hình 5.7 tách điểm của 10 CV xếp đầu cho JD Graphic Designer theo sáu yếu tố, tính trên bản ghi NER [TK]. Cả 10 CV "
        "đều đạt tối đa ở số năm kinh nghiệm, chức danh, bằng cấp và ngoại ngữ, nên thứ hạng do kỹ năng và ngữ nghĩa quyết "
        "định: CV_197 dẫn đầu (0,897) với mức phủ kỹ năng cao nhất và điểm ngữ nghĩa tối đa. Biểu đồ tương tự cho cả 10 JD nằm "
        "trong outputs/figures/report_dataviz_20261206/v3_tk/ (match.jd chạy trên outputs/records_20261206)."), contains=True)


# ----------------------------------------------------------------------------- chapters 6-7, references, appendices
def chapters_6_7(doc: Doc) -> None:
    tbl = table_after(doc, "Bảng 6.2.")
    trs = tbl.findall(q("tr"))
    tbl.remove(trs[-1])
    for cells in [
            ["26/10/2026", "Gộp nhãn còn 11 lớp; tinh chỉnh ba mô hình YOLO (YOLO11s – COCO, YOLO26n, YOLO11s từ YOLO v2)",
             "data/processed/yolo/merged, models/merged/, outputs/layout_experiments/2026-10-26/"],
            ["10/2026 – 31/10/2026", "Gán nhãn lại toàn bộ theo 9 lớp; chia lại 231/29/29 CV",
             "Project_NewLabel.json, data/processed/yolo/v3/split.json"],
            ["31/10 – 03/11/2026", "Tinh chỉnh bốn bộ phát hiện YOLO và hai bộ phân loại dòng (PhoBERT, LayoutLMv3); so sánh "
             "các pipeline P1–P3b", "models/v3/, outputs/layout_experiments/2026-10-31/ và 2026-11-03/"],
            ["11/11/2026", "So khớp JD sáu yếu tố, kỹ năng bắt buộc, bộ phân loại kỹ năng", "match/match.yaml, docs/metrics.md"],
            ["13/11/2026", "Sắp xếp lại thư mục dự án", "_archive/2026-11-13/MOVES.md"],
            ["trước 06/12/2026", "Ứng dụng web CV Hub (FastAPI)", "app/server.py, app/web/"],
            ["06/12/2026", "Sửa lỗi vỡ âm tiết (data/processed/ner/v2); huấn luyện PhoBERT-CRF và hai thí nghiệm cắt bỏ qua 3 seed; thay "
             "models/ner.pt; đo lại phân tích lỗi và thời gian; so khớp JD trên bản ghi NER; báo cáo v8, v9",
             "experiments/ner/v2_*, outputs/ner/summary_20261206/, outputs/report_20261206/"]]:
        add_row(tbl, cells, like=-2)

    doc.sub_text("bộ dữ liệu 290 CV có nhãn bố cục 9 lớp (2.170 hộp trên 289 CV) và nhãn NER 9 loại",
                 "bộ dữ liệu gồm 289 CV có nhãn bố cục 9 lớp (2.170 hộp) và 290 CV có nhãn NER 9 loại")
    doc.sub_text("thêm BiGRU (vẫn chạy trên CPU) đạt 79,1% (+9,9 điểm, khoảng tin cậy không chứa 0)",
                 "thêm BiGRU (vẫn chạy trên CPU) đạt 79,1% (+9,9 điểm, khoảng tin cậy không chứa 0; 77,3 ± 1,6 qua 3 seed)")
    doc.sub_text("YOLO11s kết hợp LayoutLMv3 đạt 84,5% (độ chính xác theo dòng 93,3%, +15,3 điểm)",
                 "YOLO11s kết hợp LayoutLMv3 đạt 84,5% (độ chính xác theo dòng 93,3%, +15,3 điểm; cao nhất trong các pipeline "
                 "được báo cáo)")
    doc.sub_text("huấn luyện trên 290 CV (4.910 thực thể) chia theo mẫu", "huấn luyện trên 290 CV (4.917 thực thể) chia theo mẫu")
    doc.sub_text("đạt F1 strict 88,8% trên tập test và 70,2% trên CV thật (trung bình 3 seed);",
                 "đạt F1 strict 88,8% trên tập test và 70,2% trên CV thật (trung bình 3 seed; mô hình triển khai: 89,8% và "
                 "73,5%);")
    doc.replace_par("– Hai ứng dụng trên bản ghi chạy hoàn toàn cục bộ", para(
        "– Hai ứng dụng trên bản ghi chạy hoàn toàn cục bộ và được đánh giá ở mức thử nghiệm khả thi: so khớp JD theo sáu yếu "
        "tố đạt P@5 = 0,74 và nDCG@5 = 0,83 trên 10 JD với nhãn proxy theo chức danh (chưa có nhãn người chấm); trong cùng điều "
        "kiện, bản ghi NER đạt 0,70 và 0,77, tức chưa cải thiện so với bản ghi nhãn yếu. RAG lai có bộ lọc đạt Recall@5 = 0,80 "
        "và MRR = 0,82 trên 424 câu hỏi tự sinh (RQ5)."))
    doc.replace_par("– Đối chiếu với chỉ tiêu ở Mục 1.5", para(
        "– Đối chiếu với chỉ tiêu ở Mục 1.5: phát hiện section đạt độ chính xác theo từ 94,1% với P3b và 92,1% với P1' (chỉ "
        "tiêu ≥ 85%: đạt); NER đạt F1 70,2% trên CV thật so với mốc ≈ 76 của bốn trường khó trong [1] (chưa đạt); về thời "
        "gian, bước đọc và tách section bằng luật mất khoảng 40 ms/CV trên CPU và toàn bộ lệnh kèm NER mất 0,18 giây/CV trên "
        "GPU, còn thời gian toàn bộ lệnh trên CPU cần được đo lại trước khi kết luận về chỉ tiêu dưới 1 giây/CV; P3b mất khoảng "
        "0,6 giây/trang trên GPU."))
    doc.sub_text("Tập CV thật để đánh giá NER chỉ có 8 CV (169 thực thể)", "Tập CV thật để đánh giá NER chỉ có 8 CV (168 thực thể)")
    leak = doc.find("– Tập test bố cục nhỏ (29 CV)", heading=False)
    doc.insert_after(leak, para(
        "– Mô hình NER triển khai là một lần chạy duy nhất và không tái lập tuyệt đối được vì huấn luyện trên GPU không tất "
        "định; bộ phát hiện của P3b được chọn theo mAP trên tập test. Thời gian chạy toàn bộ lệnh đầu cuối trên CPU chưa có số "
        "đo tin cậy."))
    doc.insert_after(leak, para(
        "– Rò rỉ dữ liệu chưa loại hết: ở NER, cặp CV_249 (test) và CV_118 (train) có nội dung gần trùng (độ chứa 0,656) nhưng "
        "nằm ở hai nhóm mẫu khác nhau; ở bố cục, 6/29 CV test và 9/29 CV val có CV cùng mẫu trong tập train. Các con số trên "
        "test vì vậy có thể hơi lạc quan, nhất là với các mô hình nhìn ảnh trang."))
    doc.sub_text("so khớp JD và RAG mới được đánh giá bằng nhãn tự động, JD là JD mẫu tự soạn.",
                 "so khớp JD và RAG mới được đánh giá bằng nhãn tự động, JD là JD mẫu tự soạn; với nhãn proxy, bản ghi NER chưa "
                 "cho kết quả so khớp tốt hơn bản ghi nhãn yếu, và nhãn proxy dựng từ chức danh thiên vị yếu tố chức danh.")


def references(doc: Doc) -> None:
    for old, new in [
            ("T. M. Ngo, Q. N. T. Nguyen,", "T. M. Ngo, Q. N. Nguyen,"),
            ("Article ID 5761287, 2018.", "Article ID 5761287, 2018, doi: 10.1155/2018/5761287."),
            ("“A practical method for occupational skills detection in Vietnamese job listings,” arXiv:2210.14607, 2022.",
             "“A practical method for occupational skills detection in Vietnamese job listings,” in Proc. ACIIDS 2022, LNCS, "
             "Springer, 2022, pp. 571–581, doi: 10.1007/978-3-031-21743-2_46."),
            ("IEEE Access, 2024, doi: 10.1109/ACCESS.2024.3510581.",
             "IEEE Access, vol. 12, pp. 181808–181822, 2024, doi: 10.1109/ACCESS.2024.3510581."),
            ("M. Wei, Y. He, “Robust Layout-aware IE for Visually Rich Documents with Pre-trained Language Models,” in Proc. "
             "SIGIR ’20, 2020.",
             "M. Wei, Y. He, Q. Zhang, “Robust Layout-aware IE for Visually Rich Documents with Pre-trained Language Models,” "
             "in Proc. SIGIR ’20, 2020, pp. 2367–2376, doi: 10.1145/3397271.3401442."),
            ("A Multi-Granularity Multi-Modal Pre-Training Approach,” arXiv:2404.13067, 2024.",
             "A Multi-Granularity Multi-Modal Pre-Training Approach,” in Proc. IEEE ICME 2024, pp. 1–6, "
             "doi: 10.1109/ICME57554.2024.10687439."),
            ("Resume Information Extraction and Evaluation,” arXiv:2510.09722, 2025.",
             "Resume Information Extraction and Evaluation,” arXiv preprint arXiv:2510.09722, 2025."),
            ("Scientific Reports, 2025.", "Scientific Reports, vol. 15, Art. no. 23761, 2025, doi: 10.1038/s41598-025-07439-y."),
            ("Large-Scale Data Construction,” arXiv:2503.17213, 2025.",
             "Large-Scale Data Construction,” arXiv preprint arXiv:2503.17213, 2025."),
            ("L. V. Pham, S. N. Vu, V. V. Nguyen, “Study of Information Extraction in Resume,” báo cáo kỹ thuật (chưa công bố), "
             "Trường ĐH Công nghệ – ĐHQG Hà Nội, 2018.",
             "V. V. Nguyen, L. V. Pham, S. N. Vu, “Study of Information Extraction in Resume,” bản thảo chưa công bố, VNU-UET "
             "eprint 3349, Trường ĐH Công nghệ – ĐHQG Hà Nội, 2018."),
            ("in Proc. EMNLP, 2025, pp. 31919–31945.", "in Proc. EMNLP, 2025, pp. 31907–31933, doi: 10.18653/v1/2025.emnlp-main.1626."),
            ("Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15 (hiệu lực từ 01/01/2026); Chính phủ, Nghị định 356/2025/NĐ-CP hướng dẫn "
             "thi hành.",
             "Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15 (hiệu lực từ 01/01/2026); Chính phủ, Nghị định 356/2025/NĐ-CP ngày "
             "31/12/2025 quy định chi tiết thi hành (hiệu lực từ 01/01/2026)."),
            ("PLoS One, 21(7): e0353166, 2026.", "PLoS One, 21(7): e0353166, 2026, doi: 10.1371/journal.pone.0353166."),
            ("Evaluation, and Governance,” arXiv:2609.04286, 2026.",
             "Evaluation, and Governance,” arXiv preprint arXiv:2609.04286, 2026."),
    ]:
        doc.sub_text(old, new)


def appendices(doc: Doc, I: dict) -> None:
    lines = []
    for label, kws in I["kw"].items():
        lines.append(f"  {label}:")
        lines += [f"    - {k}" for k in kws[:8]] + (["    - …"] if len(kws) > 8 else [])
    replace_block(doc, "SUMMARY:", "...", lines)
    doc.sub_text("Các lệnh bổ sung ngày 06/12/2026 (dữ liệu NER, huấn luyện NER và trích xuất đầu cuối):",
                 "Các lệnh dưới đây tạo ra các bảng và hình của kết quả chính (chạy từ D:\\Final trong .venv; dòng bắt đầu bằng "
                 ":: là chú thích):")
    replace_block(doc, "python scripts/fix_broken_syllables.py --src data/processed/ner/v1 --dst data/processed/ner/v2 --cv-dir data/raw/cv",
                  "python app\\demo_gradio.py", [
        "cd /d D:\\Final && .venv\\Scripts\\activate",
        ":: 1. Bố cục 9 lớp (Mục 4.2, 4.6) – Bảng 5.13–5.16, Hình 4.1, 4.2, 5.4, 5.5",
        "python scripts\\check_duplicate.py",
        "python training\\split_dataset.py --src data\\interim\\ls_rounds\\newlabel_2026-10-31 --dst data/processed/yolo/v3 --seed 42",
        "python training\\train.py --mode finetune --data data\\processed\\yolo\\v3\\data.yaml --arch yolo11s --epochs 100 --batch 4 "
        "--lr0 0.001 --name v3_yolo11s_coco --save-as models\\v3\\yolo11s_coco.pt",
        "::   tương tự cho yolo26n_coco, yolo11s_v2init (--weights models\\layout_yolo_v2.pt) và yolo11s_doclaynet",
        "python training\\evaluate.py --data data\\processed\\yolo\\v3\\data.yaml --models yolo11s_coco=models\\v3\\yolo11s_coco.pt "
        "yolo26n_coco=models\\v3\\yolo26n_coco.pt yolo11s_v2init=models\\v3\\yolo11s_v2init.pt "
        "yolo11s_doclaynet=models\\v3\\yolo11s_doclaynet.pt",
        "python -m training.line_classifier --weights models\\v3\\yolo11s_coco.pt models\\v3\\yolo26n_coco.pt "
        "models\\v3\\yolo11s_v2init.pt models\\v3\\yolo11s_doclaynet.pt --lm phobert layoutlmv3",
        ":: 2. NER (Mục 4.3, 4.8, 5.6) – Bảng 4.1, 5.5, 5.6, Hình 5.3",
        "python scripts\\fix_broken_syllables.py --src data/processed/ner/v1 --dst data/processed/ner/v2 --cv-dir data/raw/cv",
        "bash scripts/run_ner_ablation.sh",
        "python scripts\\ner_summary.py --prefix v2_ --out outputs\\ner\\summary_20261206",
        "python -m ner.train --train data\\processed\\ner\\v2\\train.json --test data\\processed\\ner\\v2\\test.json --test-real "
        "data\\processed\\ner\\v2\\test_real.json --model vinai/phobert-base --batch 8 --seed 42 --out experiments\\ner\\v2_phobert_crf_merged_s42",
        "::   sao lưu models\\ner.pt cũ rồi chép experiments\\ner\\v2_phobert_crf_merged_s42\\best.pt thành models\\ner.pt",
        "python scripts\\ner_error_analysis.py --ckpt models\\ner.pt --tasks data\\processed\\ner\\v2\\test_real.json "
        "--out outputs\\report_20261206\\remeasure\\error_analysis\\test_real",
        ":: 3. Bản ghi JSON và so khớp JD (Mục 5.9, 5.10) – Bảng 5.9, Hình 5.7",
        "python -m cvparse.structure data/raw/cv --out outputs\\records_20261206\\records.jsonl",
        "python -m match.jd --jd-dir data\\external\\jd_samples --top 10 --records outputs\\records_20261206\\records.jsonl "
        "--out outputs\\match_20261206_tk",
        "python outputs\\match_eval_20261206\\fixed_labels.py",
        "python -m match.evaluate --labels outputs\\match_eval_20261206\\labels_proxy_weak_titles.csv --records "
        "outputs\\match_eval_20261206\\records_tk_common.jsonl --out outputs\\match_eval_20261206\\fixed_tk_jd10",
        ":: 4. RAG và ứng dụng",
        "python -m rag.rag --build && python -m rag.evaluate",
        "python -m app.server --host 127.0.0.1 --port 8000"])
    # L2: appendix table numbered C.1 (SEQ restarts at the appendix heading)
    cap = find_caption(doc, "Bảng 7.")
    t = next(t for t in cap.iter(q("t")) if t.text and t.text.startswith("Bảng 7."))
    t.text = t.text.replace("Bảng 7.", "Bảng C.", 1)


# ----------------------------------------------------------------------------- main
def main() -> None:
    I = load_inputs()
    with zipfile.ZipFile(SRC) as z:
        doc = Doc(z.read("word/document.xml"))
        media = Media(z.read("word/_rels/document.xml.rels"))
        for n, png in enumerate(["hinh_3_1_kien_truc_tong_the", "hinh_3_2_luong_dieu_huong", "hinh_3_3_phobert_crf",
                                 "hinh_3_4_quy_trinh_du_lieu", "hinh_3_5_so_khop_jd", "hinh_3_6_rag"], 1):
            swap_figure(doc, media, f"Hình 3.{n}.", FIG / f"so_do/{png}.png")
        chapter_5(doc, I, media)   # first: renumbers figure references before other text is inserted
        front_and_intro(doc, I)
        chapters_2_3(doc, I)
        chapter_4(doc, I, media)
        chapters_6_7(doc)
        references(doc)
        appendices(doc, I)
        parts = {"word/document.xml": doc.tostring(),
                 "word/_rels/document.xml.rels": etree.tostring(media.rels, xml_declaration=True, encoding="UTF-8",
                                                                standalone=True)}
        parts.update(media.files)
        with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as out:
            for item in z.infolist():
                if item.filename.endswith("/"):
                    continue
                out.writestr(item, parts.pop(item.filename, None) or z.read(item.filename))
            for name, data in parts.items():
                out.writestr(name, data)
    print(f"-> {DST}")


if __name__ == "__main__":
    main()
