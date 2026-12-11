"""Demo Gradio: upload CV -> xem vùng layout, thứ tự đọc, text sau hậu xử lý, JSON.

python app/demo_gradio.py            (mở http://127.0.0.1:7860)
"""
from __future__ import annotations

import json
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from config import IMGSZ, RENDER_DPI, RUNS_DIR, WEIGHTS_DIR, auto_device  # noqa: E402
from cvparse.pipeline import CVLayoutPipeline, PipelineConfig  # noqa: E402

JD_DIR = ROOT / "data" / "external" / "jd_samples"
OUT_DIR = Path(tempfile.gettempdir()) / "cvparse_demo"  # one folder, files overwritten per CV name
OUT_DIR.mkdir(exist_ok=True)
JD_SAMPLES = {p.stem: p for p in sorted(JD_DIR.glob("*.txt"))}

FILE_TYPES = [".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"]


def find_weights() -> dict:
    found = {}
    for p in sorted(WEIGHTS_DIR.glob("*.pt")):          # D:\Final\models\scratch.pt, finetune.pt
        if not p.stem.startswith("_tmp"):
            found[p.stem] = str(p)
    for p in sorted(RUNS_DIR.glob("**/weights/best.pt")):  # D:\Final\experiments\<run>\weights\best.pt
        found[f"{p.parents[1].name}/best"] = str(p)
    return found


WEIGHTS = find_weights()


@lru_cache(maxsize=4)
def get_pipeline(weights_path: str, ocr_engine: str) -> CVLayoutPipeline:
    return CVLayoutPipeline(weights_path, device=auto_device(), imgsz=IMGSZ, ocr_engine=ocr_engine)


def _cfg(conf, iou, dpi, text_mode, order) -> PipelineConfig:
    return PipelineConfig(conf=float(conf), iou=float(iou), dpi=int(dpi),
                          text_mode=text_mode, order_strategy=order)


def run_single(file, model_name, conf, iou, dpi, text_mode, ocr_engine, order):
    if not file:
        raise gr.Error("Hãy upload một CV.")
    if model_name not in WEIGHTS:
        raise gr.Error(f"Chưa có trọng số trong {WEIGHTS_DIR} hoặc {RUNS_DIR}.")
    res = get_pipeline(WEIGHTS[model_name], ocr_engine).run(file, _cfg(conf, iou, dpi, text_mode, order))

    gallery = [(im, f"Trang {i + 1}") for i, im in enumerate(res.annotated_images())]
    data = res.to_dict()
    table = [[r["order"], r["page"] + 1, r["label"], round(r["score"], 3), r["source"],
              len(r["text"]), r["text"][:80].replace("\n", " ⏎ ")] for r in data["regions"]]
    tmp = OUT_DIR / f"{Path(file).stem}_layout.json"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    t = res.timings
    stats = (f"**{len(res.pages)} trang · {len(res.sections)} mục · "
             f"{sum(r.label != 'UNASSIGNED' for r in res.regions)} vùng**  \n"
             f"Text layer: {', '.join('có' if p.has_text_layer else 'không' for p in res.pages)}  \n"
             f"Thời gian: chuẩn hoá {t['normalize']:.2f}s · YOLO {t['layout']:.2f}s · "
             f"lấy chữ {t['extract']:.2f}s · hậu xử lý {t['postprocess']:.2f}s · **tổng {t['total']:.2f}s**")
    md_path = tmp.with_name(f"{Path(file).stem}.md")
    md_path.write_text(res.to_markdown(), encoding="utf-8")  # from this run; no second pass over the CV
    return gallery, stats, res.to_markdown(), table, data, str(tmp), str(md_path)


def cv_markdown(file) -> str:
    """Normalized Markdown (cvparse.structure.to_markdown) for PDF, DOCX and images:
    sections by CVExtractor (rules on the document, YOLO + OCR for scans), entities from the
    NER checkpoint if present, else weak labels."""
    from cvparse.structure import to_markdown
    return to_markdown(get_extractor().extract(Path(file)))


@lru_cache(maxsize=1)
def get_extractor():
    from config import NER_WEIGHTS
    from cvparse.structure import CVExtractor
    if NER_WEIGHTS.exists():
        from ner.predict import NerPredictor
        predictor = NerPredictor(NER_WEIGHTS)  # device: cuda if available, else cpu
    else:
        from ner.weak_label import WeakLabeler
        predictor = WeakLabeler()
    return CVExtractor(predictor)


def run_markdown(file):
    if not file:
        raise gr.Error("Hãy upload một CV.")
    md = cv_markdown(file)
    path = OUT_DIR / f"{Path(file).stem}.md"
    path.write_text(md, encoding="utf-8")
    return md, str(path)


@lru_cache(maxsize=1)
def get_matcher():
    from match.jd import Matcher
    return Matcher()


def default_weights():
    """match.yaml weights as percentages, in FACTORS order (pre-filled, HR can edit)."""
    import yaml
    from match.jd import DEFAULT_CFG, FACTORS, normalize_weights
    w = normalize_weights(yaml.safe_load(DEFAULT_CFG.read_text(encoding="utf-8"))["weights"])
    return [round(w[k] * 100) for k in FACTORS]


def run_match(jd_text, top_k, important, required, *weights):
    if not (jd_text or "").strip():
        raise gr.Error("Hãy nhập hoặc chọn một JD.")
    from match.jd import FACTORS, explain, normalize_weights
    split = lambda s: [x for x in (s or "").split(",") if x.strip()] or None      # noqa: E731
    try:
        w = normalize_weights(dict(zip(FACTORS, weights)))
    except ValueError:
        raise gr.Error("Cần ít nhất một trọng số lớn hơn 0.")
    jd, top = get_matcher().run("jd", jd_text, int(top_k), weights=w, important=split(important),
                                required=split(required))
    req = get_matcher().vocab.resolve(split(required) or []) if split(required) else jd.required
    info = (f"**{jd.title}** · vị trí: {jd.position or 'chưa rõ'}  \n"
            f"Kỹ năng trích từ JD: {', '.join(jd.skills) or '-'}  \n"
            f"Bắt buộc: {', '.join(req) or '-'} · là lợi thế: {', '.join(jd.preferred) or '-'} · "
            f"ngoại ngữ: {', '.join(jd.languages) or '-'}  \n"
            f"Kinh nghiệm tối thiểu: {jd.min_years:g} năm · Bậc học yêu cầu: {jd.degree_level}  \n"
            f"Trọng số: {', '.join(f'{k} {v:.0%}' for k, v in w.items())}")
    rows = [[i, m.cv, f"{m.score:.0%}", " ".join((m.job_title or "").split()),
             *[f"{m.parts[k]:.0%}" for k in FACTORS], explain(m, jd)]
            for i, m in enumerate(top, 1)]
    return info, rows


def load_jd(name):
    return JD_SAMPLES[name].read_text(encoding="utf-8") if name in JD_SAMPLES else ""


@lru_cache(maxsize=1)
def get_rag_index():
    from rag.rag import OUT_DIR, CVIndex
    if not (OUT_DIR / "chunks.jsonl").exists():
        raise gr.Error("Chưa có chỉ mục: chạy python -m rag.rag --build")
    return CVIndex.load(OUT_DIR)


def run_rag(question, k, use_filters):
    if not (question or "").strip():
        raise gr.Error("Hãy nhập câu hỏi.")
    from rag.rag import answer
    res = answer(get_rag_index(), question, int(k), bool(use_filters))
    head = f"*Chế độ trả lời: {res['mode']} · bộ lọc: {res['filters'] or 'không'}*\n\n"
    rows = [[i, s["cv"], s["name"], s["section"], s["score"], s["text"][:200].replace("\n", " ⏎ ")]
            for i, s in enumerate(res["sources"], 1)]
    return head + res["answer"].replace("\n", "  \n"), rows


def run_compare(file, model_a, model_b, conf, iou, dpi, text_mode, ocr_engine, order):
    if not file:
        raise gr.Error("Hãy upload một CV.")
    outs = []
    for name in (model_a, model_b):
        if name not in WEIGHTS:
            raise gr.Error(f"Không tìm thấy trọng số: {name}")
        res = get_pipeline(WEIGHTS[name], ocr_engine).run(file, _cfg(conf, iou, dpi, text_mode, order))
        imgs = [(im, f"{name} – trang {i + 1}") for i, im in enumerate(res.annotated_images())]
        regs = [r for r in res.regions if r.label != "UNASSIGNED"]
        unassigned = sum(len(r.words) for r in res.regions if r.label == "UNASSIGNED")
        info = (f"**{name}**: {len(regs)} vùng, {len(res.sections)} mục, "
                f"score TB {sum(r.score for r in regs) / max(1, len(regs)):.2f}, "
                f"{unassigned} từ không thuộc vùng nào, YOLO {res.timings['layout']:.2f}s")
        outs += [imgs, info]
    return outs


def build_ui():
    names = list(WEIGHTS) or ["(chưa có trọng số)"]
    default_a = "scratch" if "scratch" in WEIGHTS else names[0]
    default_b = "finetune" if "finetune" in WEIGHTS else names[-1]

    with gr.Blocks(title="CV Layout Pipeline") as demo:
        gr.Markdown("## CV Layout Pipeline\nChuẩn hoá → YOLO layout → Text layer / OCR → Hậu xử lý "
                    "(thứ tự đọc, nối trang). Đầu ra là JSON theo mục, sẵn sàng cho NER.")
        with gr.Row():
            file = gr.File(label="CV (PDF / DOCX / ảnh)", file_types=FILE_TYPES, type="filepath")
            with gr.Column():
                with gr.Row():
                    conf = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="Confidence")
                    iou = gr.Slider(0.1, 0.9, 0.5, step=0.05, label="NMS IoU")
                    dpi = gr.Slider(100, 300, RENDER_DPI, step=25, label="DPI render",
                                    info="Nên giữ = RENDER_DPI lúc gán nhãn")
                with gr.Row():
                    text_mode = gr.Radio(["auto", "text_layer", "ocr"], value="auto", label="Nguồn chữ")
                    ocr_engine = gr.Radio(["easyocr", "tesseract"], value="easyocr", label="OCR")
                    order = gr.Radio(["x_first", "y_first"], value="x_first", label="Thứ tự đọc",
                                     info="x_first: hợp CV 2 cột")
        common = [conf, iou, dpi, text_mode, ocr_engine, order]

        with gr.Tab("Chạy pipeline"):
            with gr.Row():
                model = gr.Dropdown(names, value=default_b, label="Model")
                btn = gr.Button("Chạy", variant="primary")
            stats = gr.Markdown()
            with gr.Row():
                gallery = gr.Gallery(label="Vùng layout (#thứ tự đọc)", columns=2, height=720)
                text_md = gr.Markdown(label="Text theo mục", height=720)
            table = gr.Dataframe(headers=["#", "Trang", "Nhãn", "Score", "Nguồn", "Số ký tự", "Trích đoạn"],
                                 label="Các vùng theo thứ tự đọc", wrap=True)
            with gr.Row():
                js = gr.JSON(label="JSON (đầu vào cho NER)")
                dl = gr.File(label="Tải JSON")
                dl_md = gr.File(label="Tải Markdown")
            btn.click(run_single, [file, model] + common, [gallery, stats, text_md, table, js, dl, dl_md])

        with gr.Tab("Markdown CV"):
            gr.Markdown("PDF/DOCX → section (luật PDF/DOCX) → thực thể (NER nếu có `models/ner.pt`, "
                        "nếu chưa thì nhãn yếu) → Markdown chuẩn hoá.")
            btn_md = gr.Button("Tạo Markdown", variant="primary")
            with gr.Row():
                md_view = gr.Markdown(height=720)
                md_file = gr.File(label="Tải .md")
            btn_md.click(run_markdown, [file], [md_view, md_file])

        with gr.Tab("Match JD"):
            with gr.Row():
                jd_pick = gr.Dropdown(list(JD_SAMPLES), label="JD mẫu (tự soạn)", value=None)
                top_k = gr.Slider(3, 30, 10, step=1, label="Top-k CV")
                btn_jd = gr.Button("Xếp hạng CV", variant="primary")
            jd_text = gr.Textbox(lines=10, label="Mô tả công việc (JD)")
            gr.Markdown("Trọng số từng yếu tố (%): điền sẵn theo `match/match.yaml`, HR sửa được; "
                        "tổng tự quy về 100%. Đặt Nội dung = 0 thì không cần mô hình E5.")
            labels = ["Kỹ năng", "Nội dung (E5)", "Số năm KN", "Chức danh", "Bằng cấp", "Ngoại ngữ"]   # FACTORS order
            with gr.Row():
                w_inputs = [gr.Number(v, label=lab, minimum=0, precision=0) for lab, v in zip(labels, default_weights())]
            with gr.Row():
                jd_imp = gr.Textbox(label="Kỹ năng quan trọng (cách nhau bằng dấu phẩy)", placeholder="Python, SQL")
                jd_req = gr.Textbox(label="Kỹ năng bắt buộc (thiếu thì bị trừ điểm)", placeholder="Docker")
            jd_info = gr.Markdown()
            jd_table = gr.Dataframe(headers=["#", "CV", "Điểm chung", "Chức danh", *labels, "Giải thích"], wrap=True)
            jd_pick.change(load_jd, [jd_pick], [jd_text])
            btn_jd.click(run_match, [jd_text, top_k, jd_imp, jd_req, *w_inputs], [jd_info, jd_table])

        with gr.Tab("Hỏi đáp CV"):
            gr.Markdown("Truy hồi các đoạn CV (E5 + BM25). Nếu máy có Ollama chạy ở localhost:11434 thì mô hình "
                        "cục bộ viết câu trả lời; nếu không thì trả lời trích xuất kèm nguồn. Dữ liệu không rời máy.")
            with gr.Row():
                question = gr.Textbox(label="Câu hỏi", placeholder="Ví dụ: Ứng viên nào biết Photoshop? / CV_12 học trường nào?")
                rag_k = gr.Slider(1, 10, 5, step=1, label="Số đoạn")
                rag_f = gr.Checkbox(True, label="Lọc theo CV/section đoán từ câu hỏi")
                btn_q = gr.Button("Hỏi", variant="primary")
            rag_ans = gr.Markdown()
            rag_src = gr.Dataframe(headers=["#", "CV", "Ứng viên", "Section", "Điểm", "Trích đoạn"], wrap=True)
            btn_q.click(run_rag, [question, rag_k, rag_f], [rag_ans, rag_src])

        with gr.Tab("So sánh scratch vs finetune"):
            with gr.Row():
                ma = gr.Dropdown(names, value=default_a, label="Model A")
                mb = gr.Dropdown(names, value=default_b, label="Model B")
                btn2 = gr.Button("So sánh", variant="primary")
            with gr.Row():
                with gr.Column():
                    ia = gr.Markdown()
                    ga = gr.Gallery(columns=1, height=760)
                with gr.Column():
                    ib = gr.Markdown()
                    gb = gr.Gallery(columns=1, height=760)
            btn2.click(run_compare, [file, ma, mb] + common, [ga, ia, gb, ib])
    return demo


if __name__ == "__main__":
    build_ui().launch()
