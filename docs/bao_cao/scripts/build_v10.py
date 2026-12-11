"""Build report v10 from v9: leakage-controlled re-evaluation, P3b chosen on val, early label rounds moved to an appendix.

    python docs/bao_cao/scripts/build_v10.py
    powershell -ExecutionPolicy Bypass -File docs/bao_cao/scripts/update_fields.ps1 -Path docs/bao_cao/Bao-cao-khoa-luan-trich-xuat-CV-v10.docx

Inputs (read only): Bao-cao-khoa-luan-trich-xuat-CV-v9.docx, outputs/report_20261207/ner_no249/results.json,
outputs/report_20261207/layout_clean/results.json, outputs/layout_experiments/2026-11-03/metrics.json,
figures in outputs/figures/report_v10_20261207/. Output: Bao-cao-khoa-luan-trich-xuat-CV-v10.docx (v9 is not modified).

Order matters: body references are renumbered first (Chapter 5 sections 5.3, 5.4, 5.11 -> Appendix D), so every
text written afterwards already uses the v10 numbers.
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v8 import ROOT, Doc, Media, caption, find_caption, frag, para, q, swap_figure, table, vn  # noqa: E402
from build_v9 import M, set_par_text  # noqa: E402

SRC = ROOT / "docs/bao_cao/cu/Bao-cao-khoa-luan-trich-xuat-CV-v9.docx"
DST = ROOT / "docs/bao_cao/Bao-cao-khoa-luan-trich-xuat-CV-v10.docx"
FIG = ROOT / "outputs/figures/report_v10_20261207"
NER = ROOT / "outputs/report_20261207/ner_no249/results.json"
LAY = ROOT / "outputs/report_20261207/layout_clean/results.json"
REFIT = ROOT / "outputs/report_20261207/layout_clean_refit/results.json"  # P1'/P3b on the clean subset, if re-fitted
MET = ROOT / "outputs/layout_experiments/2026-11-03/metrics.json"

# v9 number -> v10 number, per reference kind. "D.x" = Appendix D.
SEC = {"5.3": "D.1", "5.4": "D.2", "5.4.1": "D.3", "5.5": "5.3", "5.6": "5.4", "5.7": "5.5", "5.8": "5.6",
       "5.9": "5.7", "5.10": "5.8", "5.11": "D.4", "5.12": "5.9"}
TAB = {"5.2": "D.1", "5.3": "D.2", "5.4": "D.3", "5.5": "5.2", "5.6": "5.3", "5.7": "5.4", "5.8": "5.5", "5.9": "5.6",
       "5.10": "5.7", "5.11": "D.4", "5.12": "D.5", "5.13": "5.8", "5.14": "5.9", "5.15": "5.11", "5.16": "5.12"}
FIGS = {"5.1": "D.1", "5.2": "D.2", "5.3": "5.1", "5.4": "5.2", "5.5": "5.3", "5.6": "5.4", "5.7": "5.5"}
KIND = {"mục": SEC, "bảng": TAB, "hình": FIGS}
NUM = re.compile(r"(?<![\d.])5\.\d+(?:\.\d+)?(?![\d])")
KEY = re.compile(r"(Mục|mục|Bảng|bảng|Hình|hình)\s")
GAP = re.compile(r"^(?:\s|,|;|–|-|và|hoặc|\d+\.\d+(?:\.\d+)?|D\.\d+)*$")
P3B = "yolo:yolo11s_v2init+layoutlmv3"  # best val macro-F1 among the P3b variants (86.04 vs 85.97 DocLayNet)


def pct(x: float, d: int = 1) -> str:
    return vn(100 * x, d)


def ci(r: dict, k: str = "macro_f1") -> str:
    a, b = r[f"{k}_ci"]
    return f"{pct(r[k])} [{pct(a)}; {pct(b)}]"


def signed(x: float) -> str:
    return ("+" if x >= 0 else "−") + vn(abs(x), 1)


# ----------------------------------------------------------------------------- renumbering
def renumber(doc: Doc) -> list[str]:
    """Map every "Mục/Bảng/Hình 5.x" in body text to its v10 number. Captions, TOC and list-of-figure entries are
    fields (Word recomputes them); headings are renamed explicitly. Returns numbers left untouched (for review)."""
    left = []
    for p in doc.body.iter(q("p")):
        s = doc.style(p)
        if s == "Caption" or s.startswith("TOC") or s.startswith("Heading") or "TableofFigures" in s.replace(" ", ""):
            continue
        ts = [t for t in p.iter(q("t")) if t.text]
        full = "".join(t.text for t in ts)
        subs = []
        for m in NUM.finditer(full):
            keys = list(KEY.finditer(full, 0, m.start()))
            k = keys[-1] if keys else None
            if not k or not GAP.match(full[k.end():m.start()]):
                left.append(full[max(0, m.start() - 40): m.end() + 10])
                continue
            new = KIND[k.group(1).lower()].get(m.group())
            if new:
                subs.append((m.start(), m.end(), new))
        pos, j = 0, 0
        for t in ts:  # apply right-to-left inside each w:t; a number split across runs would be a bug
            a, b = pos, pos + len(t.text)
            mine = [x for x in subs if a <= x[0] < b]
            assert all(e <= b for _, e, _ in mine), full
            txt = t.text
            for st, en, new in sorted(mine, reverse=True):
                txt = txt[:st - a] + new + txt[en - a:]
            t.text = txt
            pos = b
            j += len(mine)
        assert j == len(subs)
    return left


def heading(doc: Doc, old: str, new: str, style: str | None = None) -> None:
    h = doc.find(old, heading=True)
    set_par_text(h, new)
    if style:
        h.find(q("pPr")).find(q("pStyle")).set(q("val"), style)


def relabel_caption(doc: Doc, contains: str, kind: str, restart: bool = False) -> None:
    caps = [el for el in doc.children() if el.tag == q("p") and doc.style(el) == "Caption" and contains in doc.text(el)]
    assert len(caps) == 1, (contains, len(caps))
    t = next(t for t in caps[0].iter(q("t")) if t.text and t.text.startswith(f"{kind} 5."))
    t.text = t.text.replace(f"{kind} 5.", f"{kind} D.", 1)
    if restart:  # SEQ restarts at Heading 1 (PHỤ LỤC); Table C.1 comes first, so D.1 must reset it
        it = next(i for i in caps[0].iter(q("instrText")) if "SEQ" in i.text)
        it.text = it.text.replace("\\s 1", "\\r 1 \\s 1")


# ----------------------------------------------------------------------------- appendix D
def move_rounds(doc: Doc) -> None:
    kids = doc.children()
    idx = lambda start: next(i for i, el in enumerate(kids) if el.tag == q("p")  # noqa: E731
                             and doc.style(el).startswith("Heading") and doc.text(el).startswith(start))
    blocks = kids[idx("5.3. Kết quả mô hình YOLO"): idx("5.5. Phân tích lỗi")] + \
        kids[idx("5.11. So sánh các mô hình layout"): idx("5.12. Kết quả trên bộ nhãn 9 lớp")]
    assert not any(el.find(".//" + q("sectPr")) is not None for el in blocks)
    end = doc.body.find(q("sectPr"))
    head = frag('<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Phụ lục D. Các vòng thí nghiệm trên bộ 13 '
                'và 11 lớp</w:t></w:r></w:p>' + para(
                    "Phụ lục này giữ lại hai vòng thí nghiệm trước khi gán nhãn lại (Mục 4.2), chuyển từ Chương 5 của "
                    "bản trước. Các phân tích ở đây (rò rỉ dữ liệu của mô hình v1, luật so với học máy khi nhãn chưa "
                    "nhất quán) dẫn tới quyết định gán lại nhãn 9 lớp; mọi kết luận của khóa luận dựa trên bộ 9 lớp ở "
                    "Mục 5.9. Số thứ tự bảng và hình trong phụ lục bắt đầu bằng D."))
    for el in head + blocks:
        end.addprevious(el)
    heading(doc, "5.3. Kết quả mô hình YOLO", "D.1. Kết quả mô hình YOLO v2 (13 lớp)", "Heading3")
    heading(doc, "5.4. So sánh các phương pháp phát hiện section",
            "D.2. So sánh các phương pháp phát hiện section (13 lớp)", "Heading3")
    heading(doc, "5.4.1. Kết quả theo từng lớp", "D.3. Kết quả theo từng lớp (13 lớp)", "Heading3")
    heading(doc, "5.11. So sánh các mô hình layout sau khi gộp nhãn",
            "D.4. So sánh các mô hình layout sau khi gộp nhãn (11 lớp)", "Heading3")
    for n, (cap, kind) in enumerate([("Kết quả YOLO11s theo các lần đánh giá", "Bảng"),
                                     ("lần chạy ngày 16/10/2026", "Bảng"),
                                     ("F1 theo lớp trên tập test (%)", "Bảng"),
                                     ("So sánh ba mô hình YOLO sau khi gộp nhãn", "Bảng"),
                                     ("mức dòng sau khi gộp nhãn (%, 11 lớp)", "Bảng"),
                                     ("đường đứt: bộ luật", "Hình"),
                                     ("của bộ luật, BiGRU, phương án lai và YOLO v2", "Hình")]):
        relabel_caption(doc, cap, kind, restart=n == 0)
    # the moved intro paragraph described its old place in Chapter 5
    doc.sub_text("Mục D.1 và D.2 trình bày vòng thí nghiệm đầu tiên trên bộ nhãn 13 lớp (tháng 10/2026). Phần này được "
                 "giữ lại vì chứa", "Mục D.1–D.3 trình bày vòng thí nghiệm đầu tiên trên bộ nhãn 13 lớp (tháng 10/2026), "
                 "giữ lại vì chứa")


# ----------------------------------------------------------------------------- numbers
def load() -> dict:
    ner = json.loads(NER.read_text(encoding="utf-8"))
    lay = json.loads(LAY.read_text(encoding="utf-8"))
    met = json.loads(MET.read_text(encoding="utf-8"))["results"]
    val_pick = max((k for k in met if k.endswith("+layoutlmv3")), key=lambda k: met[k]["val"]["macro_f1"])
    assert val_pick == P3B, val_pick
    refit = json.loads(REFIT.read_text(encoding="utf-8")) if REFIT.exists() else None
    return {"ner": ner, "lay": lay, "met": met, "refit": refit}


def p3b(I: dict) -> dict:
    t, v, r = I["met"][P3B]["test"], I["met"][P3B]["val"], I["met"]["rules"]["test"]
    d = t["macro_f1_diff_ci"]
    return {"f1": pct(t["macro_f1"]), "ci": f"[{pct(t['macro_f1_ci'][0])}; {pct(t['macro_f1_ci'][1])}]",
            "line": pct(t["line_acc"]), "word": pct(t["word_acc"]), "val": pct(v["macro_f1"]),
            "delta": signed(100 * (t["macro_f1"] - r["macro_f1"])),
            "dci": f"[{signed(100 * d[0])}; {signed(100 * d[1])}]"}


# ----------------------------------------------------------------------------- edit helpers
def par_with(doc: Doc, contains: str):
    hits = [p for p in doc.children() if p.tag == q("p") and contains in doc.text(p)]
    assert len(hits) == 1, (contains, len(hits))
    return hits[0]


def replace_tail(doc: Doc, start: str, new: str) -> None:
    """Replace a paragraph's text from `start` to its end."""
    full = doc.text(par_with(doc, start))
    doc.sub_text(full[full.index(start):], new)


def cap_with(doc: Doc, contains: str):
    hits = [p for p in doc.children() if p.tag == q("p") and doc.style(p) == "Caption" and contains in doc.text(p)]
    assert len(hits) == 1, (contains, len(hits))
    return hits[0]


def set_row(tbl, row: int, cells: list[str]) -> None:
    from build_v9 import set_cell
    tr = tbl.findall(q("tr"))[row]
    for tc, text in zip(tr.findall(q("tc")), cells, strict=True):
        if text is not None:
            set_cell(tc, text)


def omml_formula() -> str:
    """s(R,J) = (1 − 0,5·n_miss/n_req) · Σ_k w_k s_k  (weights listed in the bullets below the formula)."""
    font = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
    W_ = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    r = lambda t, plain=False: (f'<m:r>{"<m:rPr><m:sty m:val=\"p\"/></m:rPr>" if plain else ""}{font}'  # noqa: E731
                                f'<m:t xml:space="preserve">{t}</m:t></m:r>')
    sub = lambda b, s, plain=True: (f'<m:sSub><m:sSubPr><m:ctrlPr>{font}</m:ctrlPr></m:sSubPr><m:e>{r(b)}</m:e>'  # noqa: E731
                                    f'<m:sub>{r(s, plain)}</m:sub></m:sSub>')
    frac = (f'<m:f><m:fPr><m:type m:val="lin"/><m:ctrlPr>{font}</m:ctrlPr></m:fPr><m:num>{sub("n", "miss")}</m:num>'
            f'<m:den>{sub("n", "req")}</m:den></m:f>')
    nary = (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/>'
            f'<m:ctrlPr>{font}</m:ctrlPr></m:naryPr><m:sub>{r("k")}</m:sub><m:sup/>'
            f'<m:e>{sub("w", "k", False)}{r(" ", True)}{sub("s", "k", False)}</m:e></m:nary>')
    return (f'<m:oMath xmlns:m="{M}" xmlns:w="{W_}">{r("s(R, J) = ")}{r("(1 − 0,5 · ", True)}{frac}{r(") · ", True)}'
            f'{nary}</m:oMath>')


def set_formula(doc: Doc) -> None:
    hits = [p for p in doc.children() if p.tag == q("p") and "(3.2)" in doc.text(p) and p.find(f"{{{M}}}oMath") is not None]
    assert len(hits) == 1, len(hits)
    old = hits[0].find(f"{{{M}}}oMath")
    old.addprevious(etree.fromstring(omml_formula()))
    hits[0].remove(old)


# ----------------------------------------------------------------------------- content
def clean_table(doc: Doc, I: dict) -> tuple[str, dict]:
    res = I["lay"]["results"]
    rows_spec = [("P1. Luật", "rules"), ("P2. YOLO26n", "yolo:yolo26n_coco"), ("P2'. YOLO11s (COCO)", "yolo:yolo11s_coco"),
                 ("YOLO11s (khởi tạo YOLO v2)", "yolo:yolo11s_v2init"),
                 ("YOLO11s (khởi tạo DocLayNet)", "yolo:yolo11s_doclaynet"),
                 ("P3a. YOLO11s + PhoBERT", "yolo:yolo11s_coco+phobert"), ("PhoBERT theo dòng", "phobert")]
    refit = (I["refit"] or {}).get("results", {})
    rows, deltas = [], {}
    for name, k in rows_spec + [("P1'. Luật + BiGRU", "hybrid"), ("P3b. YOLO11s (v2) + LayoutLMv3", P3B)]:
        r = res.get(k) or refit.get(k)
        if r is None:
            rows.append([name, "—", "chưa đo*", "—", "—", "—"])
            continue
        a, b = r["test29"], r["clean23"]
        deltas[k] = 100 * (b["macro_f1"] - a["macro_f1"])
        rows.append([name, pct(a["macro_f1"]), ci(b), signed(deltas[k]), pct(a["word_acc"]), pct(b["word_acc"])])
    xml = (caption(5, "Phát hiện section trên 23 CV test không chung mẫu với tập train, so với đủ 29 CV "
                      "(macro-F1 theo dòng và độ chính xác theo từ, %, 9 lớp)")
           + table(["Pipeline", "29 CV", "23 CV sạch [CI 95%]", "Chênh lệch", "Acc. từ 29", "Acc. từ 23"], rows,
                   [2700, 900, 1900, 1100, 1000, 1000]))
    return xml, deltas


def edits(doc: Doc, I: dict) -> None:
    P = p3b(I)
    res = I["lay"]["results"]
    ner = I["ner"]
    m249 = pct(ner["mean_3seed"]["test_no249"]["f1_mean"])
    tk, tk249 = (pct(ner["v2_phobert_crf_merged_s42"][s]["f1"]) for s in ("test", "test_no249"))
    seeds249 = [pct(ner[r]["test_no249"]["f1"]) for r in ("v2_phobert_crf_s42", "v2_phobert_crf_s1", "v2_phobert_crf_s2")]
    n249 = ner["v2_phobert_crf_s42"]["test_no249"]["support"]
    xml, D = clean_table(doc, I)
    lo, hi = signed(min(D.values())), signed(max(D.values()))
    rng = f"từ {lo} đến {hi} điểm"
    rules23 = 100 * res["rules"]["clean23"]["macro_f1"]
    y23 = {k: 100 * res[k]["clean23"]["macro_f1"] for k in ("yolo:yolo11s_coco", "yolo:yolo26n_coco")}
    gap = f"{vn(min(y23.values()) - rules23, 1)}–{vn(max(y23.values()) - rules23, 1)}"

    # --- abstracts, chapter 1
    doc.sub_text("YOLO11s kết hợp LayoutLMv3 đạt 84,5% (độ chính xác theo dòng 93,3%), cao nhất trong các pipeline được "
                 "báo cáo và hơn bộ luật 15,3 điểm.",
                 f"YOLO11s kết hợp LayoutLMv3 (tổ hợp chọn theo tập val) đạt {P['f1']}% (độ chính xác theo dòng "
                 f"{P['line']}%), hơn bộ luật {P['delta'][1:]} điểm. Chấm lại trên 23 CV kiểm thử không chung mẫu thiết kế "
                 f"với tập huấn luyện, macro-F1 của bộ luật và các pipeline YOLO thay đổi {rng}.")
    doc.sub_text("YOLO11s with LayoutLMv3 refinement is the best reported pipeline at 84.5 (93.3% line accuracy, +15.3 over "
                 "rules), while a text-only PhoBERT classifier overfits.",
                 f"YOLO11s with LayoutLMv3 refinement, chosen on validation, reaches {P['f1'].replace(',', '.')} "
                 f"({P['line'].replace(',', '.')}% line accuracy, {P['delta'].replace(',', '.')} over rules), while a "
                 "text-only PhoBERT classifier overfits; on the 23 test CVs sharing no template with training, the rule "
                 f"parser and YOLO pipelines move by {lo.replace(',', '.').replace('−', '-')} to "
                 f"{hi.replace(',', '.')} points.")
    doc.sub_text("còn YOLO11s kết hợp LayoutLMv3 đạt 84,5%, hơn bộ luật 15,3 điểm với khoảng tin cậy không chứa 0 (Mục 5.9).",
                 f"còn YOLO11s kết hợp LayoutLMv3 (chọn theo tập val) đạt {P['f1']}%, hơn bộ luật {P['delta'][1:]} điểm "
                 "với khoảng tin cậy không chứa 0; trên 23 CV test không chung mẫu với tập train, bộ luật và các pipeline "
                 f"YOLO thay đổi {rng} (Mục 5.9).")
    doc.sub_text("đạt F1 thực thể 88,8% trên CV mẫu chưa gặp",
                 f"đạt F1 thực thể 88,8% trên CV mẫu chưa gặp ({m249}% khi bỏ một CV test gần trùng với tập train)")
    doc.sub_text("thêm vị trí và ảnh trang (YOLO11s + LayoutLMv3) đạt 84,5%, cao nhất trong các pipeline được báo cáo;",
                 f"thêm vị trí và ảnh trang (YOLO11s + LayoutLMv3, chọn theo tập val) đạt {P['f1']}%;")

    # --- chapter 3: formula (3.2) on one line, weights in the bullets
    set_formula(doc)
    doc.sub_text("là bắt buộc (Hình 3.5):", "là bắt buộc (Hình 3.5); w_k là trọng số của yếu tố k, tổng các trọng số bằng 1:")

    # --- chapter 4
    doc.sub_text("Số liệu trong báo cáo giữ nguyên cách chia; ảnh hưởng của cặp này được ghi ở phần hạn chế (Mục 7.2).",
                 f"Số liệu trong báo cáo giữ nguyên cách chia. Chấm lại khi bỏ CV_249 khỏi tập test, F1 trung bình 3 seed "
                 f"chỉ đổi từ 88,8% thành {m249}% (mô hình triển khai: {tk}% thành {tk249}%), nên cặp này hầu như không "
                 "ảnh hưởng tới kết luận (Mục 5.4).")
    doc.sub_text("chọn một trong năm JD mẫu", "chọn một trong mười JD mẫu")

    # --- chapter 5 intro and RQ summary
    doc.sub_text("Mục D.1, D.2 và D.4 là các vòng thí nghiệm trước trên bộ 13 và 11 lớp, được giữ lại để thấy tiến trình;",
                 "Các vòng thí nghiệm trước trên bộ 13 và 11 lớp được chuyển sang Phụ lục D;")
    doc.sub_text("YOLO11s kết hợp LayoutLMv3 đạt 84,5% (+15,3 [+4,6; +24,0]).",
                 f"YOLO11s kết hợp LayoutLMv3, tổ hợp chọn theo val, đạt {P['f1']}% ({P['delta']} {P['dci']}). Trên 23 CV "
                 f"test không chung mẫu với tập train, bộ luật đạt {vn(rules23, 1)}% và YOLO11s "
                 f"{vn(y23['yolo:yolo11s_coco'], 1)}%: rò rỉ mẫu không làm thay đổi thứ tự các phương pháp.")
    doc.sub_text("bộ luật còn dẫn đầu.", "bộ luật còn dẫn đầu (Phụ lục D).")
    doc.sub_text("88,8 ± 0,9% trên CV mẫu và", f"88,8 ± 0,9% trên CV mẫu ({m249}% khi bỏ CV_249, gần trùng một CV train) và")
    doc.sub_text("85,9–94,1% số từ", f"85,9–{P['word']}% số từ")
    doc.sub_text("có CV cùng mẫu nằm trong tập train (Mục 7.2).",
                 "có CV cùng mẫu nằm trong tập train (Mục 7.2); kết quả trên 23 CV test còn lại ở Mục 5.9 (Bảng 5.10).")

    # --- 5.4 NER: CV_249
    kq = par_with(doc, "Kết quả chung. Mô hình đề xuất đạt micro-F1")
    doc.insert_after(kq, para(
        f"**Ảnh hưởng của cặp gần trùng CV_249–CV_118** (Mục 4.3). Bỏ CV_249 khỏi tập test (còn 35 CV, {n249} thực thể), "
        f"F1 của ba seed là {', '.join(seeds249[:2])} và {seeds249[2]}% (trung bình {m249}%, so với 88,8% trên đủ 36 CV); "
        f"mô hình triển khai đạt {tk249}% (so với {tk}%). Chênh lệch 0,1 điểm nhỏ hơn nhiều độ lệch giữa các seed, nên "
        "rò rỉ này không làm thay đổi kết luận. Ba lần chạy theo seed được chấm lại với đúng tiền tố section lúc huấn "
        "luyện (nhãn section chưa gộp) và tái lập chính xác F1 đã ghi trong log huấn luyện (outputs/report_20261207/ner_no249)."))

    # --- 5.4–5.5 timing and pros/cons rows of P3b
    doc.sub_text("Chậm nhất (612 ms/trang trên GPU)", "Chậm nhất (604 ms/trang trên GPU)")
    doc.sub_text("(F1 hộp 73,8 so với 83,3)", "(F1 hộp 71,6 so với 80,4 của bộ phát hiện)")
    doc.sub_text("Macro-F1 84,5% và độ chính xác theo dòng 93,3%",
                 f"Macro-F1 {P['f1']}% và độ chính xác theo dòng {P['line']}% (tổ hợp chọn theo val)")
    doc.sub_text("P3b. YOLO11s + LayoutLMv3", "P3b. YOLO11s (khởi tạo YOLO v2) + LayoutLMv3")
    doc.sub_text("612 ms/trang", "604 ms/trang")

    # --- 5.7 readiness, 5.9 nine classes
    doc.sub_text("92,1% với P1' và 94,1% với P3b", f"92,1% với P1' và {P['word']}% với P3b")
    tbl = cap_with(doc, "Các pipeline phát hiện section ở mức dòng (%, 9 lớp)").getnext()
    set_row(tbl, -1, ["P3b. YOLO + LayoutLMv3", "YOLO11s (khởi tạo YOLO v2), hộp tinh chỉnh theo LayoutLMv3", P["val"],
                      f"{P['f1']} {P['ci']}", P["line"], P["word"], f"{P['delta']} {P['dci']}", "604"])
    replace_tail(doc, "Bộ phát hiện của P2', P3a và P3b là YOLO11s khởi tạo từ COCO",
                 f"P3b là tổ hợp có macro-F1 trên val cao nhất trong bốn tổ hợp YOLO + LayoutLMv3 (bộ phát hiện YOLO11s "
                 f"khởi tạo từ YOLO v2, val {P['val']}; tổ hợp khởi tạo từ DocLayNet xếp thứ hai với val 86,0 và test 84,7). "
                 "Bản trước chọn bộ phát hiện theo mAP trên tập test (YOLO11s khởi tạo từ COCO, Bảng 5.8), cho P3b 84,5%; "
                 "vì cách chọn đó dùng chính tập test nên được thay bằng cách chọn theo val. Bộ phát hiện của P2' và P3a vẫn "
                 "là YOLO11s khởi tạo từ COCO; nếu chọn theo val, P2' sẽ là YOLO11s khởi tạo từ DocLayNet (val 78,9; test "
                 "75,8) và P3a gần như không đổi (80,4).")
    doc.sub_text("84,5% và độ chính xác dòng 93,3%, hơn bộ luật 15,3 điểm",
                 f"{P['f1']}% và độ chính xác dòng {P['line']}%, hơn bộ luật {P['delta'][1:]} điểm")
    two = par_with(doc, "Hai điều cần lưu ý khi đọc Bảng 5.9.")
    replace_tail(doc, "Thứ hai, dữ liệu bố cục được chia theo CV",
                 "Thứ hai, dữ liệu bố cục được chia theo CV chứ không theo mẫu thiết kế: 6/29 CV test (CV_5, 47, 105, 118, "
                 "129, 226) có CV cùng mẫu trong tập train, nên các mô hình nhìn ảnh trang có thể được lợi. Bảng 5.10 chấm "
                 f"lại các pipeline trên 23 CV test còn lại ({str(I['lay']['n_lines']['clean23'])[:-3]}.{str(I['lay']['n_lines']['clean23'])[-3:]} dòng có nhãn).")
    doc.insert_after(two, xml + para(
        f"Trên 23 CV sạch, macro-F1 thay đổi {rng} so với đủ 29 CV, nhỏ hơn nhiều độ rộng khoảng tin cậy. Các pipeline "
        f"nhìn ảnh trang giảm nhẹ (YOLO11s {signed(D['yolo:yolo11s_coco'])}; YOLO26n {signed(D['yolo:yolo26n_coco'])}); "
        f"bộ luật không học từ tập train nên mức tăng {signed(D['rules'])} của nó chỉ phản ánh độ khó của 6 CV bị loại. "
        f"Rò rỉ mẫu vì vậy có thể làm kết quả YOLO lạc quan khoảng 1 điểm nhưng không đổi thứ tự: YOLO11s và YOLO26n "
        f"(khởi tạo COCO) vẫn hơn bộ luật {gap} điểm. Cột 29 CV là lần chấm lại ngày 07/12/2026 bằng các mô hình đã lưu: "
        "khớp Bảng 5.9 với YOLO, lệch 0,1 điểm với bộ luật (sau khi sửa cách nối span, Mục 4.3) và PhoBERT, 0,7 điểm "
        "với P3a (suy luận trên GPU không tất định). (*) P1' và P3b chưa được chấm trên tập này vì bộ phân loại BiGRU và "
        "LayoutLMv3 của lần chạy 03/11/2026 không được lưu; chấm lại cần huấn luyện lại (khoảng 4 phút trên CPU và "
        "28 phút trên GPU). Nguồn: outputs/report_20261207/layout_clean."))
    doc.sub_text("trong khi LayoutLMv3 cải thiện thêm 3,3 điểm.",
                 "trong khi LayoutLMv3 cải thiện thêm 3,3 điểm với cùng bộ phát hiện YOLO11s khởi tạo từ COCO "
                 "(84,5% so với 81,2%).")
    doc.sub_text("F1 của hộp giảm từ 83,3 xuống 73,8 với LayoutLMv3,",
                 "F1 của hộp giảm từ 83,3 xuống 73,8 khi tinh chỉnh hộp của YOLO11s khởi tạo từ COCO bằng LayoutLMv3 "
                 "(từ 80,4 xuống 71,6 với bộ phát hiện của P3b),")

    # --- chapter 7
    doc.sub_text("YOLO11s kết hợp LayoutLMv3 đạt 84,5% (độ chính xác theo dòng 93,3%, +15,3 điểm; cao nhất trong các "
                 "pipeline được báo cáo).",
                 f"YOLO11s kết hợp LayoutLMv3, tổ hợp chọn theo val, đạt {P['f1']}% (độ chính xác theo dòng {P['line']}%, "
                 f"{P['delta']} điểm). Trên 23 CV test không chung mẫu với tập train, bộ luật và các pipeline YOLO thay đổi "
                 f"{rng}, nên rò rỉ mẫu không làm thay đổi thứ tự các phương pháp.")
    doc.sub_text("độ chính xác theo từ 94,1% với P3b", f"độ chính xác theo từ {P['word']}% với P3b")
    doc.sub_text("kết quả của các mô hình nhìn ảnh trang (YOLO, LayoutLMv3) có thể cao hơn trên CV có bố cục mới.",
                 "kết quả của các mô hình nhìn ảnh trang (YOLO, LayoutLMv3) trên CV có bố cục mới có thể thấp hơn. P1' và "
                 "P3b chưa được chấm trên 23 CV test không chung mẫu (Bảng 5.10).")
    replace_tail(doc, "– Rò rỉ dữ liệu chưa loại hết",
                 f"– Rò rỉ dữ liệu: ở NER, cặp CV_249 (test) và CV_118 (train) gần trùng nội dung (độ chứa 0,656); bỏ "
                 f"CV_249, F1 trung bình 3 seed đổi từ 88,8% thành {m249}%. Ở bố cục, 6/29 CV test và 9/29 CV val có CV "
                 f"cùng mẫu trong tập train; trên 23 CV test còn lại, macro-F1 của bộ luật và các pipeline YOLO thay đổi "
                 f"{rng}. Ảnh hưởng đo được nhỏ, nhưng tập val vẫn chứa mẫu trùng nên việc chọn mô hình theo val có thể "
                 "hơi lạc quan.")
    doc.sub_text("bộ phát hiện của P3b được chọn theo mAP trên tập test.",
                 f"đến bản trước, bộ phát hiện của P3b được chọn theo mAP trên tập test; từ bản này P3b được chọn theo val "
                 f"({P['f1']}% so với 84,5%).")

    # --- appendix B: the new evaluation commands
    lc = par_with(doc, "python -m training.line_classifier --weights")
    from build_v9 import clone_after
    p = clone_after(lc, "python outputs\\report_20261207\\layout_clean\\run.py")
    clone_after(p, "python outputs\\figures\\report_v10_20261207\\plot_v10.py")
    clone_after(par_with(doc, "python scripts\\ner_summary.py --prefix v2_"), "python outputs\\report_20261207\\ner_no249\\run.py")


def rename_ch5_headings(doc: Doc) -> None:
    for el in doc.children():
        if el.tag == q("p") and doc.style(el).startswith("Heading"):
            m = re.match(r"^(5\.\d+)\. ", doc.text(el))
            if m and m.group(1) in SEC and not SEC[m.group(1)].startswith("D"):
                t = next(t for t in el.iter(q("t")) if t.text)
                assert t.text.startswith(m.group(0)), doc.text(el)
                t.text = t.text.replace(m.group(1), SEC[m.group(1)], 1)


# ----------------------------------------------------------------------------- main
def main() -> None:
    I = load()
    with zipfile.ZipFile(SRC) as z:
        doc = Doc(z.read("word/document.xml"))
        media = Media(z.read("word/_rels/document.xml.rels"))
        swap_figure(doc, media, "Hình 5.4.", FIG / "hinh_5_1_macro_f1_ci.png")   # cached v9 caption numbers
        swap_figure(doc, media, "Hình 5.5.", FIG / "hinh_5_2_f1_theo_lop.png")
        left = renumber(doc)
        move_rounds(doc)
        rename_ch5_headings(doc)
        edits(doc, I)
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
    print("numbers left as is:", *left, sep="\n  ")
    print(f"-> {DST}")


if __name__ == "__main__":
    main()
