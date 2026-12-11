# CV Layout Pipeline (YOLO → Text layer/OCR → Hậu xử lý)

## Bắt đầu nhanh

```bat
cd /d D:\Final
.venv\Scripts\activate
pip install -r requirements.txt

:: --- Train ---
python training\labelstudio_to_yolo.py --export D:\Final\labelstudio\export.json
python training\split_dataset.py --overwrite
python training\train.py --mode finetune --batch 4
python training\download_doclaynet.py --file yolov11s-doclaynet.pt
python training\train.py --mode finetune --batch 4 --weights D:\Final\models\pretrained\yolov11s-doclaynet.pt --name finetune_doclaynet_yolo11s --save-as D:\Final\models\finetune_doclaynet.pt
python training\train.py --mode scratch --batch 4
python training\evaluate.py --models scratch=D:\Final\models\scratch.pt finetune_coco=D:\Final\models\finetune.pt finetune_doclaynet=D:\Final\models\finetune_doclaynet.pt

:: --- Gán nhãn (terminal 1) ---
python labelstudio\make_config.py
python labelstudio\label_studio.py

:: --- ML backend (terminal 2; venv riêng, cần Git, chỉ tạo 1 lần) ---
python -m venv D:\Final\envs\lsml
D:\Final\envs\lsml\Scripts\python -m pip install -r labelstudio\ml_backend\requirements.txt
python labelstudio\run_ml_backend.py --python D:\Final\envs\lsml\Scripts\python.exe

:: --- Demo ---
python app\demo_gradio.py
```
Chi tiết Label Studio: `labelstudio\README.md`.

---

```
CV (PDF/DOCX/ảnh) → Chuẩn hoá → YOLO layout → [Text layer | OCR] → Hậu xử lý → JSON theo mục
   normalize.py      layout.py    extract.py / ocr.py               postprocess.py   pipeline.py
```
Dừng ở bước hậu xử lý: trường `sections` trong JSON là đầu vào cho NER (PhoBERT-CRF) chạy theo từng vùng.

## Mở rộng: Markdown, nhãn yếu NER, Match JD, RAG

| Module | Lệnh | Đầu ra |
|---|---|---|
| Markdown chuẩn hóa | `python -m cvparse.structure data/raw/cv --out outputs/records/records_weak.jsonl --md-dir outputs/markdown --weak` | `outputs/markdown/*.md` |
| Nhãn yếu NER | `python -m ner.weak_label --cv-dir data/raw/cv --out outputs/ner_weak/ner_tasks_prelabeled.json` | task Label Studio có predictions |
| Match JD | `python -m match.jd --jd-dir data/external/jd_samples`, `python -m match.evaluate --proxy` | `outputs/match/` |
| RAG | `python -m rag.rag --build`, `python -m rag.rag "câu hỏi"`, `python -m rag.evaluate` | `outputs/rag/` |

DOCX đi thẳng nhánh luật (`layout_mode=auto`), không cần LibreOffice. Tài liệu báo cáo (metrics, sơ đồ, điều hướng, lệnh chạy) nằm trong `docs/`.

## Web ứng dụng CV Hub

Ứng dụng web cho HR: tải nhiều CV (PDF, DOCX, ảnh scan), máy chủ xử lý nền theo hàng đợi, xem văn bản theo section
có tô màu thực thể, sửa tay các trường (họ tên, vị trí, liên hệ, kỹ năng, số năm KN), đánh dấu đã kiểm tra,
tìm kiếm/lọc, xuất CSV/JSONL, và sàng lọc ứng viên theo JD (điểm 6 thành phần, kỹ năng bắt buộc, trọng số chỉnh được).

```powershell
D:\Final\.venv\Scripts\activate
python -m app.server --host 127.0.0.1 --port 8000 --device cpu   # mở http://127.0.0.1:8000
```

- Dữ liệu ở `outputs/app/` (`cvhub.sqlite`, `uploads/`), đổi bằng biến môi trường `CVHUB_DATA`. CV trùng (cùng SHA-1) không xử lý lại.
- NER dùng `models/ner.pt`; nếu chưa có thì dùng nhãn yếu. Sửa tay được lưu riêng (`edits`), bấm "Khôi phục kết quả máy" để bỏ.
- API: `GET /api/cvs`, `POST /api/cvs` (multipart `files`), `GET|PATCH|DELETE /api/cvs/{id}`, `POST /api/match`, `GET /api/export?format=csv`.
  Tài liệu tự sinh ở `http://127.0.0.1:8000/api/docs`.

## Cấu trúc thư mục

Sắp xếp lại ngày 2026-11-13 và 2026-12-10; danh sách di chuyển nằm ở `_archive\2026-11-13\MOVES.md` và `_archive\2026-12-10\MOVES.md`.

```
D:\Final
├─ config.py              MỌI đường dẫn (BASE_DIR = D:\Final), CLASS_NAMES, RENDER_DPI, IMGSZ, BEST_WEIGHTS
├─ requirements.txt       thư viện của .venv (pin theo phiên bản đang dùng)
├─ cache.db               cache SQLite của ML backend Label Studio (giữ nguyên chỗ)
├─ README.md, CLAUDE.md
│
├─ cvparse\               pipeline chính: normalize, layout (YOLO), ocr, extract, postprocess, visualize,
│                         pipeline, cli, structure (Markdown/bản ghi CV), regex_fields
│                         doc_reader.py (PdfReader, DocxReader) + pdf_layout.py (SectionRules, SectionParser):
│                         tách section trực tiếp từ PDF/DOCX, từ điển tiêu đề ở sections.yaml
├─ ner\                   NER Transformer-CRF: data, model, train, predict, metrics, weak_label (+ weak_rules.yaml)
├─ match\                 so khớp CV ↔ JD: embed, jd, taxonomy, similar, evaluate, metrics, match.yaml
├─ rag\                   RAG trên bản ghi CV: rag, evaluate
├─ training\              labelstudio_to_yolo, split_dataset, train, evaluate, eval_pdf_rules,
│                         line_classifier, layout_lines, audit_labels, download_doclaynet
├─ labelstudio\           core, make_config, preannotate, yolo_to_tasks, retrain, auto_retrain, ml_backend\
│  ├─ label_studio.py     khởi động Label Studio (terminal 1)
│  ├─ run_ml_backend.py   khởi động ML backend (terminal 2)
│  └─ tasks\              tasks_*.json để Import vào Label Studio
├─ scripts\               tiện ích: changename, check_duplicate, check_image_only, make_test_docx, plot_*
├─ app\demo_gradio.py     demo Gradio
├─ web_demo\              demo chạy trong trình duyệt (TypeScript); build tạm ở dist-v\, bản nhúng ở dist\
├─ docs\                  tài liệu: metrics, sơ đồ, điều hướng, lệnh chạy, so khớp CV–JD
│  └─ bao_cao\            báo cáo khóa luận bản hiện hành (v10 .docx/.pdf); cu\ chứa bản cũ (v6–v9); scripts\ build_v8..v10
│
├─ data\
│  ├─ raw\                dữ liệu gốc, không sửa (hook .claude\hooks\protect_data.py chặn ghi)
│  │  ├─ cv\              296 CV PDF/DOCX đã gán nhãn (config.PDF_DIR)
│  │  ├─ cv_moi\          CV ảnh mới 2026-12-10, chưa gán nhãn: tong_hop\ (CV_moi.zip), theo_nganh\ (cv_claude.zip,
│  │  │                   tên file = ngành); 866 ảnh không trùng, ảnh trùng đã chuyển vào _archive (trung_lap.csv)
│  │  └─ labelstudio_exports\   project.json, Project_NewLabel.json (export Label Studio gốc)
│  ├─ interim\
│  │  └─ ls_rounds\       dữ liệu + log từng vòng retrain từ Label Studio (config.LS_ROUNDS_DIR)
│  ├─ processed\
│  │  ├─ yolo\            v1 (13 lớp gốc), merged (11 lớp), v3 (9 lớp, config.DATASET_DIR), v4 (= v3 + sửa box tay 2026-12-08)
│  │  └─ ner\             v1, v2 (v2 = sửa âm tiết bị tách; train/test/test_real)
│  └─ external\           jd_samples\ (JD mẫu), skills\taxonomy.yaml
├─ PNG\                   ảnh trang 300 DPI, Local storage của Label Studio (giữ ở gốc vì URL task là PNG/...)
│
├─ models\                trọng số (config.WEIGHTS_DIR)
│  ├─ ner.pt              PhoBERT-CRF đang triển khai (config.NER_WEIGHTS)
│  ├─ v3\, merged\        YOLO theo từng bộ dữ liệu (.pt, .onnx, .json thông số); BEST_WEIGHTS = v3\yolo11s_coco.pt
│  ├─ layout_yolo_v2.pt   YOLO layout 13 lớp (copy từ experiments\cv_layout_yolo_v2\weights\best.pt)
│  ├─ line_classifier\<ngày>\   PhoBERT phân loại dòng (training\line_classifier.py ghi vào đây)
│  └─ pretrained\         yolo11s.pt, yolo26n.pt, yolov11s-doclaynet.pt (dùng cho --mode finetune)
├─ experiments\           các run train/eval YOLO và NER (config.RUNS_DIR; experiments\ner\...)
├─ outputs\               kết quả pipeline/thí nghiệm
│  ├─ app\                dữ liệu CV Hub (cvhub.sqlite, uploads\)
│  ├─ sections\, ner\, ner_weak\, records\, markdown\, match\, rag\, skills\, audit\, figures\
│  ├─ layout_experiments\<ngày>\   metrics, results.md, log
│  ├─ report_<ngày>\      số liệu và script tái lập cho báo cáo
│  └─ tests\              docx_test\, image_only_test\
├─ .venv\                 venv chính
└─ _archive\<ngày>\       bản cũ/trùng đã thay thế; không xóa (truoc_khi_sua*\ = bản gốc của file đã sửa)
```

`.gitignore` bỏ qua dữ liệu lớn (data\raw, PNG, ảnh dataset), `models\`, `experiments\`, `outputs\`, `_archive\`, `*.rar`, các venv.

## Cài đặt (Windows, venv)

```bat
python -m venv .venv && .venv\Scripts\activate
:: Có GPU: cài torch CUDA trước theo pytorch.org, ví dụ
:: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```
DOCX đi nhánh luật (`layout_mode=auto`, đọc trực tiếp bằng DocxReader), không cần LibreOffice. LibreOffice (hoặc `docx2pdf` + MS Word) chỉ cần cho file `.doc` hoặc khi ép `text_mode=ocr` với DOCX. Tesseract là tuỳ chọn.
ML backend Label Studio dùng venv riêng `D:\Final\envs\lsml`.

## 1. Chuẩn bị dữ liệu từ Label Studio

Export project dạng **JSON** (không phải JSON-MIN), rồi:

```bat
python training\labelstudio_to_yolo.py --export D:\Final\labelstudio\export.json
python training\split_dataset.py --overwrite
:: mặc định: ảnh từ D:\Final\PNG -> D:\Final\data\interim\ls_rounds\raw -> D:\Final\data\processed\yolo\v1
```
Chia theo CV (1 task = 1 CV) nên các trang của cùng một CV không bị rò rỉ giữa train và test.

## 2. Train từ đầu và finetune

```bat
python training\train.py --mode scratch  --arch yolo11s --epochs 300
python training\train.py --mode finetune --arch yolo11s --epochs 100
```
| | scratch | finetune |
|---|---|---|
| Khởi tạo | `yolo11s.yaml`, trọng số ngẫu nhiên | `models\pretrained\yolo11s.pt` (COCO; không có thì Ultralytics tự tải) hoặc `--weights` của bạn |
| Optimizer / lr0 | SGD / 0.01 | AdamW / 0.001 |
| Epoch / patience | 300 / 100 | 100 / 30 |
| Tuỳ chọn | | `--freeze 10` đóng băng backbone |

Augmentation chung trong `DOC_AUG`: không lật, không xoay, mosaic nhẹ.

Hai lựa chọn mở rộng:

- **Hai giai đoạn:** `--mode scratch --data doclaynet.yaml`, sau đó `--mode finetune --weights D:\Final\experiments\<run>\weights\best.pt` (data mặc định là data/processed/yolo/v1).
- **Muốn so sánh công bằng:** giữ nguyên `--arch`, `--imgsz` và tập chia dữ liệu giữa hai chế độ.

## 3. Đánh giá

```bat
python training\evaluate.py
:: thêm model cũ: --models scratch=D:\Final\models\scratch.pt finetune=D:\Final\models\finetune.pt old=D:\Final\_archive\2026-10-22\runs_cv_layout_yolo\weights\best.pt
```
Lệnh này in bảng mAP50 / mAP50-95 / ms/img và AP theo lớp, đồng thời ghi CSV vào `experiments\eval`.

## 4. Chạy pipeline

```bat
:: weights (config.active_weights(): YOLO_WEIGHTS > models\finetune.pt > models\layout_yolo_v2.pt), DPI, IMGSZ lấy từ config.py
:: kết quả: D:\Final\outputs\<tên file>.json (+ <tên file>_p<trang>.png nếu không có --no-viz); đổi bằng --out
python -m cvparse.cli D:\Final\data\raw\cv\CV_1.pdf
python app\demo_gradio.py
```
Demo có 2 tab: **Chạy pipeline** (ảnh vùng + thứ tự đọc, text theo mục, bảng vùng, JSON tải về) và **So sánh scratch vs finetune** (hai model chạy trên cùng một CV, hiển thị cạnh nhau).

## Hậu xử lý làm gì

1. **Lấy chữ:** Trang có text layer thì lấy word từ PDF, có xử lý trang bị xoay. Trang scan hoặc ảnh thì OCR cả trang. Mỗi word được gán cho đúng 1 vùng, ưu tiên vùng nhỏ hơn khi các vùng lồng nhau. Nếu vùng rỗng trên trang có text layer thì OCR riêng vùng đó.
2. **Snap box:** Box YOLO được bó sát theo chữ thực tế. Box gốc vẫn được lưu ở trường `det_bbox`.
3. **Dựng dòng và làm sạch:** Chuẩn hoá Unicode NFC (quan trọng với tiếng Việt), chuẩn hoá bullet, bỏ ký tự ẩn và ligature, nối từ bị gạch nối cuối dòng.
4. **Thứ tự đọc:** Dùng XY-cut đệ quy. Chế độ `x_first` (mặc định) gộp các dải 2 cột liền kề để đọc hết cột trái rồi mới sang cột phải. Chế độ `y_first` là XY-cut kinh điển.
5. **Header/footer:** Bỏ số trang và các dòng lặp lại ở lề trên/dưới của nhiều trang.
6. **Nối vùng và nối trang:** Các vùng cùng nhãn liền kề trên cùng một trang được gộp lại. Vùng cuối trang p và vùng đầu trang p+1 nếu cùng nhãn cũng được gộp thành 1 mục.
7. **Chữ ngoài vùng:** Chữ không thuộc vùng nào được giữ lại trong vùng `UNASSIGNED`, giúp phát hiện các mục YOLO bỏ sót.

## Định dạng JSON

```json
{
  "sections": [{"id": 3, "label": "EXPERIENCE", "pages": [0, 1], "source": "text_layer",
                "region_orders": [3, 4, 5], "text": "Kinh nghiệm làm việc\nCông ty ABC ..."}],
  "regions":  [{"order": 0, "page": 0, "label": "PROFILE", "score": 0.93, "bbox": [...],
                "det_bbox": [...], "source": "text_layer", "text": "...", "lines": [...]}],
  "pages": [...], "timings_sec": {...}, "config": {...}
}
```
