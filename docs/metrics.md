# Metrics dùng trong khóa luận

Mỗi khối của hệ thống được đo bằng metric riêng, có script tái lập (seed 42) và file kết quả.
Số liệu trong bảng "Kết quả hiện có" là lần chạy ngày 16/10/2026; các ô "chờ" cần chạy lại khi có dữ liệu.

## 1. Phát hiện layout (section)

| Metric | Định nghĩa | Dùng cho | Script → file |
|---|---|---|---|
| mAP50 | AP trung bình các lớp, IoU ≥ 0.5 | YOLO trên ảnh trang | `training/evaluate.py` → `experiments/eval/*.csv` |
| mAP50-95 | AP trung bình IoU 0.50:0.05:0.95 (chuẩn COCO) | YOLO | như trên |
| AP theo lớp | AP50 từng section (NAME, EXPERIENCE…) | phân tích lớp khó | như trên |
| Word agreement | % từ PDF có nhãn luật = nhãn GT (box YOLO nhỏ nhất chứa tâm từ) | nhánh luật PDF | `training/eval_pdf_rules.py` |
| Line accuracy / word accuracy | % dòng (từ) gán đúng section | so sánh luật / YOLO / bộ phân loại dòng trên cùng tập dòng PDF | `training/line_classifier.py` → `outputs/layout_experiments/<ngày>/` (mô hình PhoBERT: `models/line_classifier/<ngày>/`) |
| Macro-F1 (dòng) | Trung bình F1 các lớp có mặt trong GT | không bị lớp lớn (EXPERIENCE) lấn át | như trên, kèm CI 95% bootstrap theo CV |
| ms/page | Thời gian xử lý trung bình một trang | so sánh chi phí nhánh luật và YOLO | như trên |

Vì sao cần cả hai họ metric: mAP đo box trên ảnh, nhưng đầu ra cuối cùng là **text theo section**.
Line/word accuracy đo đúng cái hệ thống dùng, và cho phép so sánh công bằng nhánh luật (không có box) với YOLO.

## 2. NER (PhoBERT-CRF)

| Metric | Định nghĩa | Script |
|---|---|---|
| Precision / Recall / F1 mức thực thể (strict) | Đúng khi khớp **cả biên và loại** (như seqeval strict) | `ner/metrics.py`, `ner/train.py` → `test_metrics.json` |
| F1 theo loại | PERSON, ADDRESS, JOB_TITLE, ORG, SCHOOL, DEGREE, MAJOR, SKILL, CERT | như trên |
| Micro-F1 / Macro-F1 | micro: gộp mọi thực thể; macro: trung bình các loại | như trên |
| Ablation | CRF vs softmax (`--no-crf`), có/không tiền tố section (`--no-section`), PhoBERT vs XLM-R | `ner/train.py` |

Trường cố định (email, SĐT, URL, ngày) **không** thuộc NER: đo bằng accuracy của regex (`cvparse/regex_fields.py`).
Nhãn yếu (`ner/weak_label.py`) chỉ dùng để gán nhãn nhanh; không được dùng làm tập test.

## 3. Trích xuất end-to-end (bản ghi CV)

| Metric | Định nghĩa |
|---|---|
| Field accuracy | % CV có trường đúng (tên, chức danh, email, SĐT) so với nhãn tay |
| Skill P/R/F1 | Trên tập kỹ năng đã chuẩn hóa (`normalize_skill`) của mỗi CV |
| Experience years MAE | Sai số tuyệt đối trung bình của số năm kinh nghiệm |

## 4. So khớp CV – JD

| Metric | Định nghĩa | Script |
|---|---|---|
| P@k | Tỉ lệ CV liên quan trong top-k | `match/evaluate.py` |
| nDCG@k | Có xét mức độ liên quan 0/1/2 và vị trí xếp hạng | như trên |
| MRR | 1 / hạng của CV liên quan đầu tiên | như trên |
| Ablation | bm25, semantic-only, skills-only, semantic+skills, factors-no-semantic, full | như trên |
| Tie share, Kendall tau | Tỉ lệ hạng kề nhau cách < 0,01 trong nhóm CV cùng vị trí; tau giữa thứ tự khi xếp riêng nhóm và trong toàn kho | `match/similar.py` → `outputs/match/similar.json` |

Nhãn người: `python -m match.evaluate --make-template 20` tạo `outputs/match/relevance_template.csv`, chấm 0/1/2.
Nhãn proxy (`--proxy`, theo chức danh CV) chỉ để so sánh biến thể, không thay nhãn người; nó không chấm được yếu tố chức danh (xem `docs/so_khop_cv_jd.md`).
Từ 11/11/2026 điểm gồm 6 yếu tố với trọng số HR sửa được; số liệu ở bảng dưới (16/10) là của công thức 4 yếu tố cũ.

## 5. Hỏi đáp (RAG)

| Metric | Định nghĩa | Script |
|---|---|---|
| Recall@k | Có đoạn chứa đáp án (hoặc CV đúng) trong top-k | `rag/evaluate.py` → `outputs/rag/eval.json` |
| MRR | 1 / hạng đoạn đúng đầu tiên | như trên |
| (khi có LLM) Faithfulness / answer correctness | Câu trả lời chỉ dựa vào nguồn, đúng với đáp án; chấm tay 50 câu | — |

Câu hỏi sinh tự động từ bản ghi (kỹ năng, trường, công ty; hỏi theo tên và theo mã CV).

## Kết quả hiện có (16/10/2026)

| Khối | Cấu hình | Kết quả |
|---|---|---|
| Luật PDF | word agreement | test **85,5%** (6790/7937), val 80,9% |
| YOLO11s v2 (200 CV train) | test mAP50 / mAP50-95 | 0,603 / 0,447 (val 0,692 / 0,510), 24,5 ms/ảnh |
| Line-level, test (`outputs/layout_experiments/2026-10-16`) | macro-F1 · line acc · word acc · ms/page | luật 72,9 · 83,8 · 90,0 · 60,8 — YOLO v2 59,2 · 71,7 · 73,8 · 58,6 — hybrid 70,2 · 85,1 · 91,5 · 67,1 |
| NER | entity F1 | chờ nhãn người |
| Match JD (5 JD, nhãn proxy) | full: P@5 0,72 · nDCG@5 0,85 · MRR 1,00 | semantic-only P@5 0,80; skills-only 0,40 |
| RAG (424 câu tự sinh) | hybrid + bộ lọc: R@5 0,80 · MRR 0,82 | BM25 0,56/0,51; dense 0,37/0,32 khi không lọc |
