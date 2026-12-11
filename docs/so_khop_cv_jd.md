# So khớp CV–JD theo từng yếu tố và bộ skill đa ngành (11/11/2026)

Tài liệu này mô tả phần làm theo `reports/yeu-cau-matching-cv-jd-2026-11-11.md`: bộ từ vựng kỹ năng cho mọi ngành,
điểm tương thích từng yếu tố, trọng số do HR tự điền, kỹ năng quan trọng / bắt buộc, xử lý CV gần giống, và cách đánh giá.

## 1. Bộ skill đa ngành (`data/external/skills/taxonomy.yaml`, `match/taxonomy.py`)

Ba tầng: **ngành → nhóm kỹ năng → kỹ năng** (tên chuẩn + các cách viết tiếng Việt / tiếng Anh), cộng bảng
**vị trí → kỹ năng cần thiết**. Hiện có 20 ngành, 344 kỹ năng, 93 vị trí. Kỹ năng dùng chung nhiều ngành
(tin học văn phòng, ngoại ngữ, kỹ năng mềm, quản lý chung) nằm ở khối `common`.

> Đây là **bản khởi tạo do LLM soạn** từ hiểu biết chung về tin tuyển dụng, chưa rút từ kho JD thật.
> Trước khi báo cáo số liệu cần chạy `mine` trên JD thật và kiểm tra tay một mẫu mỗi ngành.

    python -m match.taxonomy export                         # outputs/skills/skills.json, position_skills.json
    python -m match.taxonomy mine --jd-dir data/jd_corpus   # đếm skill trong kho JD
    python -m match.taxonomy mine --jd-dir data/jd_corpus --llm   # thêm đề xuất skill mới từ Ollama cục bộ

Kho JD là các file `.txt` (dòng đầu là chức danh) hoặc `.jsonl` (`{"title", "text", "industry", "source", "url", "date"}`).
`mine` ghi ra `outputs/skills/mine_<ngày>/`:

| File | Nội dung |
|---|---|
| `skills.json` | mỗi kỹ năng: cách viết, ngành, nhóm, số JD và tỉ lệ JD có nhắc |
| `position_skills.json` | mỗi vị trí: số JD, kỹ năng kèm tỉ lệ JD của vị trí đó có nhắc, và danh sách khởi tạo |
| `candidates.json` | (`--llm`) cụm từ LLM cho là kỹ năng nhưng từ điển chưa có, kèm số JD; người duyệt rồi chép vào `taxonomy.yaml` |

LLM chạy cục bộ qua Ollama, không gửi dữ liệu ra ngoài. Dự án **chưa thu JD từ web**: phần lớn trang tuyển dụng cấm
thu thập tự động trong điều khoản, nên cần chọn nguồn được phép trước.

Quy tắc của từ điển: cách viết 1–2 chữ cái (r, go, ai) không được khớp riêng lẻ; một cách viết chỉ thuộc một kỹ năng;
cụm chỉ xuất hiện bên trong cụm dài hơn thì bỏ ("SEO" trong "viết bài chuẩn SEO").

## 2. Điểm từng yếu tố (`match/jd.py`, `match/match.yaml`)

| Yếu tố | Cách tính (0–100%) | Trọng số mặc định |
|---|---|---|
| Kỹ năng (`skills`) | tổng trọng số kỹ năng JD có trong CV / tổng trọng số kỹ năng JD | 35% |
| Nội dung (`semantic`) | cosine E5 giữa JD và hồ sơ CV, chuẩn hóa theo `semantic_scale` | 25% |
| Số năm (`years`) | min(1, số năm CV / số năm JD yêu cầu); JD không ghi thì 100% | 15% |
| Chức danh (`title`) | cùng vị trí 100%; cùng ngành 60%; còn lại là tỉ lệ cặp từ trùng giữa hai chức danh | 10% |
| Bằng cấp (`degree`) | đạt 100%; thấp hơn một bậc 50%; thấp hơn nữa 0% | 10% |
| Ngoại ngữ (`language`) | tỉ lệ ngoại ngữ JD yêu cầu có trong CV; JD không yêu cầu thì 100% | 5% |

**Điểm chung** = Σ trọng số × điểm yếu tố, rồi nhân hệ số phạt nếu thiếu kỹ năng bắt buộc:
`1 − 0,5 × (số kỹ năng bắt buộc thiếu / số kỹ năng bắt buộc)`.

Trọng số của từng kỹ năng bên trong yếu tố kỹ năng:

| Loại | Trọng số | Nhận biết |
|---|---|---|
| Quan trọng / bắt buộc | ×3 | HR chọn; hoặc JD ghi "bắt buộc", "required", "must have" |
| Thường | ×1 | |
| Là lợi thế | ×0,5 | mệnh đề có "lợi thế", "ưu tiên", "is a plus", "nice to have" |
| Kỹ năng mềm | ×0,5 | nhóm `soft_groups` trong từ điển |
| Suy từ vị trí | ×0,3 | JD nêu dưới 4 kỹ năng chuyên môn thì thêm kỹ năng cốt lõi của vị trí |

## 3. HR tự điền

Trọng số mặc định ở `match.yaml`; HR đổi theo từng JD, nhập số bất kỳ và hệ thống tự quy về 100%.

    python -m match.jd --jd x.txt --weights "skills=50,years=30,degree=20" --important "Python,SQL" --required SQL

Hoặc ghi ngay trong file JD (dòng bắt đầu bằng `#`):

    # weights: skills=40, semantic=20, years=20, title=10, degree=5, language=5
    # important: Python, SQL
    # required: Docker

Web demo và Gradio có ô nhập trọng số (điền sẵn, sửa được) và danh sách kỹ năng JD để bấm chọn
thường → quan trọng → bắt buộc. Đặt trọng số nội dung bằng 0 thì không cần mô hình E5.

## 4. CV gần giống nhau cho cùng vị trí (`match/similar.py`)

    python -m match.similar                 # -> outputs/match/similar.json
    python -m match.similar --no-semantic   # không cần mô hình E5

1. **Gần trùng**: hai CV có Jaccard trên bộ 3 từ liên tiếp ≥ 0,8 thì vào một nhóm; kết quả xếp hạng gắn cờ `dup_of`.
   Trên 290 CV hiện có 10 CV thuộc 4 nhóm.
2. **Độ dồn điểm**: với mỗi JD, lấy các CV cùng vị trí rồi đo khoảng điểm, độ lệch chuẩn và tỉ lệ hai hạng kề nhau
   cách dưới 0,01 (`tie_share`). Biến thể nào tách được CV giống nhau thì `tie_share` thấp.
3. **Độ ổn định**: xếp nhóm CV đó riêng và xếp trong toàn kho, tính Kendall tau giữa hai thứ tự.
   Chuẩn hóa min-max của yếu tố nội dung phụ thuộc vào những ai cùng nộp, nên tau có thể < 1.
   Đặt `semantic_scale.mode: fixed` (lo/hi do `match.similar` gợi ý từ phân vị 1% và 99%) thì thứ tự không đổi.
4. **Khi bằng điểm**: ít thiếu kỹ năng bắt buộc hơn → điểm kỹ năng → điểm chức danh → số năm kinh nghiệm → mã CV.

Kết quả không dùng E5 (11/11/2026, 10 JD mẫu): thêm các yếu tố làm `tie_share` giảm so với chỉ dùng kỹ năng
ở cả 3 vị trí có nhiều CV (Backend 76% → 56%, Content 68% → 50%, Thiết kế đồ họa 72% → 45%).

## 5. Đánh giá (`match/evaluate.py`)

    python -m match.evaluate --proxy                 # cần E5
    python -m match.evaluate --proxy --no-semantic   # chỉ các biến thể không cần E5
    python -m match.evaluate --make-template 20      # CSV để người gán nhãn 0/1/2

Biến thể: `bm25`, `semantic_only`, `skills_only`, `semantic+skills`, `factors_no_semantic`, `full`.

**Lưu ý**: nhãn proxy lấy từ chức danh CV, nên biến thể nào có yếu tố chức danh đều được lợi sẵn
(cột `title_leak` trong file kết quả). Nhãn proxy chỉ dùng so sánh sơ bộ; số báo cáo cần nhãn người gán.

Kết quả không dùng E5 trên 5 JD gốc, nhãn proxy (11/11/2026):

| Biến thể | P@5 | nDCG@5 | P@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|
| `skills_only`, từ điển cũ (16/10) | 0,40 | 0,41 | 0,38 | 0,39 | 0,54 |
| `skills_only`, bộ skill mới | 0,48 | 0,59 | 0,56 | 0,68 | 0,80 |
| `bm25` | 0,52 | 0,59 | 0,50 | 0,62 | 0,74 |
| `factors_no_semantic` (có lợi sẵn từ chức danh) | 0,72 | 0,88 | 0,70 | 0,88 | 1,00 |

Dòng đầu là số trong `outputs/match/eval_proxy.json` cũ; tập nhãn proxy nay lệch nhẹ vì CV thiếu chức danh ở đầu trang
được lấy chức danh từ mục kinh nghiệm. Các biến thể dùng E5 (`semantic_only`, `full`) cần chạy lại trên máy có mô hình.

## 6. RAG dùng bộ skill (`rag/rag.py`)

- "Vị trí kế toán tổng hợp cần kỹ năng gì?" được trả lời từ bộ skill (chế độ `skill_kb`), không truy xuất CV.
- "Tìm ứng viên phù hợp vị trí thiết kế đồ họa" được thêm kỹ năng cốt lõi của vị trí vào câu truy vấn trước khi truy xuất.

## 7. Các lỗi đã sửa trong lúc làm

- CV không có thực thể DEGREE/SCHOOL bị tính bậc học 0 thay vì đọc từ toàn văn (chuỗi trống có khoảng trắng).
- JD ghi "cao đẳng/đại học" bị hiểu là bắt buộc đại học; nay lấy bậc thấp nhất được nêu.
- Từ điển có nhiễu từ nhãn yếu ("sđt", "hiện tại", "điện thoại"); đã thêm vào danh sách loại.
- Tên chuẩn 1–2 chữ cái ("Go") khớp nhầm từ thường.

## 8. Chạy lại trên máy có mô hình E5

Ba lệnh đầu ghi đè `outputs/match/jd_*.json` và `eval_proxy.json` (số của công thức 4 yếu tố cũ, đang dùng trong báo cáo).
Muốn giữ thì chép `outputs/match` sang thư mục khác trước, hoặc thêm `--out outputs/match/2026-11-11` cho ba lệnh đó.

    python -m match.jd --jd-dir data/external/jd_samples --top 20
    python -m match.evaluate --proxy
    python -m match.similar
    cd web_demo
    ..\.venv\Scripts\python scripts/make_match_data.py
    ..\.venv\Scripts\python scripts/make_collection_data.py     # thêm --no-e5 nếu không có mô hình
    npm run bundle
