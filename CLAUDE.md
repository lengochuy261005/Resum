# KLTN – Trích xuất thông tin CV tiếng Việt

## Mục tiêu
Trích xuất thông tin từ CV (PDF, DOCX, ảnh scan): phát hiện layout (section) → text theo section → PhoBERT-CRF NER.
Đây là khóa luận tốt nghiệp; code cần rõ ràng, tái lập được, dễ đưa vào báo cáo.

## Nguyên tắc: layout detection theo loại đầu vào
Render PDF/DOCX thành ảnh rồi chạy YOLO làm mất thông tin có sẵn và giảm độ chính xác.
Vì vậy:
- PDF có text layer → tự phát hiện layout từ cấu trúc PDF (PyMuPDF: page.get_text("dict") cho block/line/span kèm font, size, flags bold, bbox).
- DOCX → tự phát hiện layout từ cấu trúc Word (python-docx + đọc XML): style Heading, bold, cỡ chữ, bảng, text box (w:txbxContent), header/footer.
- Ảnh scan, hoặc PDF không có text layer (ví dụ CV Canva xuất chữ dạng outline) → YOLO + OCR (nhánh dự phòng).
Mọi nhánh trả về cùng một định dạng:
  [{section_label, heading_text, text, source: "pdf"|"docx"|"yolo", page, bbox (nếu có)}]

## Phát hiện tiêu đề section (PDF và DOCX)
Một dòng là ứng viên tiêu đề nếu thỏa nhiều đặc trưng:
- Cỡ chữ lớn hơn cỡ chữ thân bài (mode của cỡ chữ toàn CV), hoặc in đậm, hoặc IN HOA, hoặc style Heading (DOCX)
- Ngắn (ít từ), không kết thúc bằng dấu chấm
- Khớp từ điển từ khóa song ngữ, so khớp sau khi chuẩn hóa (NFC, bỏ dấu, lowercase), cho phép khớp mờ
  Ví dụ: "học vấn/education" → EDUCATION, "kinh nghiệm làm việc/work experience" → EXPERIENCE,
  "kỹ năng/skills" → SKILLS, "chứng chỉ/certifications" → CERTIFICATION, "thông tin liên hệ/contact" → CONTACT...
- Tiêu đề gộp ("Học vấn & Chứng chỉ") → EDUCATION.
Text từ tiêu đề này đến tiêu đề kế tiếp thuộc cùng section.
Phần đầu CV trước tiêu đề đầu tiên → HEADER (thường chứa tên, JOB_TITLE, liên hệ).
Từ điển từ khóa và ngưỡng đặt trong file config YAML, không hard-code.

## Vấn đề bố cục cần xử lý
- CV 2 cột: phân cột theo tọa độ x của block (PDF) hoặc theo bảng/text box (DOCX), xác định section trong từng cột.
- DOCX dùng bảng để dàn trang: duyệt từng ô theo thứ tự.
- Text bị tách từng ký tự/span vụn: gộp span cùng dòng trước khi xét.
- Chuẩn hóa Unicode NFC cho tiếng Việt.

## Môi trường
- Windows, venv tại D:\Final\.venv (kích hoạt: D:\Final\.venv\Scripts\activate); dùng pathlib.
- Nhãn trong Label Studio (layout: Multi-page Document Annotation, 1 task/CV).

## Nhãn
- Layout: các section CV, có JOB_TITLE.
- NER: họ tên, liên hệ (email, SĐT, địa chỉ, link), học vấn, kỹ năng, kinh nghiệm, chứng chỉ, vị trí công việc (JOB_TITLE).

## Quy ước làm việc
- Trước khi sửa nhiều file: đọc code, nêu kế hoạch, chờ tôi xác nhận.
- Không xóa/ghi đè dữ liệu và annotation gốc; output ghi vào thư mục mới.
- Không tự cài thư viện lớn khi chưa hỏi.
- Seed cố định; log tham số và kết quả.
- Giải thích bằng tiếng Việt, comment code bằng tiếng Anh.