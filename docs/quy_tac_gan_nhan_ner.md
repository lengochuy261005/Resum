# Quy tắc gán nhãn NER (bản nháp 11/12/2026)

Áp dụng cho project NER trong Label Studio (`ner/label_config.xml`). Mục tiêu: mỗi loại thực thể được gán
cùng một cách ở mọi CV, để model học được và số đo trên CV thật đáng tin. Email, SĐT, URL, ngày tháng
**không** gán: `cvparse/regex_fields.py` đã lấy bằng regex.

Lý do có tài liệu này: phân tích lỗi ngày 06/12 (`outputs/ner/error_analysis_20261206/test_real/errors.tsv`)
cho thấy phần lớn lỗi trên CV thật là dư thực thể và lệch biên, và nhiều lỗi thật ra là nhãn gốc không thống nhất.

## Quy tắc chung

1. **Biên của span:** lấy cụm danh từ đầy đủ, bỏ dấu câu, gạch đầu dòng, dấu `:` và khoảng trắng ở hai đầu.
2. **Không gán tiền tố mô tả loại:** bỏ "Chứng chỉ", "Kỹ năng", "Công ty" khi chúng chỉ là nhãn dẫn,
   ví dụ `Chứng chỉ kĩ năng mềm: Lập kế hoạch và quản lý thời gian` → CERT = `Lập kế hoạch và quản lý thời gian`.
   Giữ lại khi là một phần của tên riêng: `Công ty TNHH ABC` → ORG = cả cụm.
3. **Một thực thể một span:** danh sách "Word, Excel, PowerPoint" là 3 SKILL. Cụm nối bằng "&" hoặc "và"
   mà diễn đạt **một** ý (`Làm việc nhóm & Hợp tác hiệu quả`) là 1 SKILL.
4. **Giữ nguyên chữ như CV:** không sửa chính tả, không gán phần chữ do OCR đọc sai thành chữ khác.

## Theo loại

| Nhãn | Gán | Không gán |
|---|---|---|
| PERSON | Họ tên ứng viên, người tham chiếu | Tên mẫu kiểu "Nguyễn Văn A" vẫn gán (là tên trong CV) |
| ADDRESS | Địa chỉ liên hệ (số nhà, đường, quận, tỉnh) | Địa điểm công ty trong mục kinh nghiệm |
| JOB_TITLE | Chức danh: tiêu đề CV, vị trí từng làm, vị trí mong muốn | "Thực tập", "Part-time" đứng một mình |
| ORG | Công ty, tổ chức, câu lạc bộ, **đơn vị cấp chứng chỉ** (Udemy, Google Digital Garage, Meta Blueprint) | Tên phòng ban chung chung ("phòng Marketing") |
| SCHOOL | Trường, học viện, trung tâm đào tạo cấp bằng | Khóa học online (đó là CERT) |
| DEGREE / MAJOR | Bậc học ("Cử nhân", "Kỹ sư") / ngành ("Kế toán") | GPA, xếp loại |
| SKILL | Kỹ năng cụ thể, cả kỹ năng mềm; Word/Excel/PowerPoint **luôn** là SKILL khi nằm trong mục kỹ năng | Câu mô tả dài ("có khả năng chịu áp lực cao trong môi trường...") |
| CERT | Tên chứng chỉ, khóa học, bài thi kèm điểm (`TOEIC 750`, `IELTS 6.5`, `Tiếng Anh B1`) | Tên tổ chức cấp (gán ORG riêng) |
| LANGUAGE | Ngoại ngữ không kèm chứng chỉ ("Tiếng Anh giao tiếp") | Có điểm/bậc → CERT |

## Ca hay nhầm

- `Google Digital Garage – Digital Marketing` → ORG = `Google Digital Garage`, CERT = `Digital Marketing`.
- `CÂU LẠC BỘ MARKETING, HỌC VIỆN NGOẠI GIAO` → 2 ORG, không gán cả dòng thành một.
- `Tiếng Anh tương đương 600 TOEIC` → CERT = cả cụm.
- Kỹ năng trong mục Kinh nghiệm (mô tả công việc) không gán SKILL; chỉ gán trong mục Kỹ năng và Tóm tắt.

## Rà lại nhãn cũ

Khi áp dụng bản này, rà lại riêng CERT, ORG và SKILL ở các CV thật (CV_253 trở đi), vì đây là ba loại
có F1 thấp nhất trên CV thật (CERT 44,6, ORG 60,2).
