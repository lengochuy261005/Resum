# Hệ thống tự điều hướng theo loại đầu vào

*(Nháp cho chương "Thiết kế hệ thống" của báo cáo; code: `cvparse/pipeline.py`, `cvparse/pdf_layout.py`, `cvparse/doc_reader.py`.)*

## 1. Vấn đề

CV đến từ nhiều nguồn: PDF xuất từ Word/Canva/TopCV, file DOCX, ảnh chụp/scan. Cách đơn giản là render mọi thứ thành
ảnh rồi chạy một mô hình phát hiện layout (YOLO). Cách này **bỏ phí thông tin có sẵn**: PDF và DOCX đã chứa chữ chính xác,
cỡ chữ, in đậm, style Heading, bảng, text box. Render thành ảnh rồi dò lại vừa chậm, vừa thêm lỗi (box lệch, OCR sai dấu).

Vì vậy hệ thống chọn nhánh xử lý **theo loại đầu vào và theo từng trang**. Nhánh mô hình (YOLO + OCR) chỉ dùng khi tài liệu
không có cấu trúc chữ.

## 2. Quy tắc điều hướng

| Đầu vào | Kiểm tra | Nhánh | Nguồn (`source`) |
|---|---|---|---|
| `.docx` | — | Đọc cấu trúc Word (`DocxReader`): style Heading, bold, cỡ chữ, bảng theo thứ tự ô, text box, header | `docx_rules` |
| `.pdf`, trang **có** text layer | `page_has_text_layer`: ≥ 30 ký tự, ≤ 10% ký tự lỗi | Luật trên PDF (`PdfReader` + `SectionParser`): span → dòng → cột → tiêu đề | `pdf_rules` |
| `.pdf`, trang **không có** text layer (scan, chữ outline của Canva) | như trên | YOLO trên ảnh trang + OCR | `ocr` |
| Ảnh (`.png/.jpg/.tif…`) | — | YOLO + OCR | `ocr` |
| Bất kỳ, `layout_mode="yolo"` | cấu hình | Bắt buộc YOLO (dùng để so sánh trong thực nghiệm) | `text_layer` / `ocr` |

Quyết định cho PDF nằm ở **mức trang**: một PDF có trang 1 là chữ và trang 2 là ảnh scan thì trang 1 đi nhánh luật,
trang 2 đi nhánh YOLO, rồi kết quả hai trang được nối theo thứ tự đọc.
Trên trang chạy YOLO mà vẫn có text layer, chữ lấy từ PDF (không OCR); vùng nào rỗng mới OCR riêng vùng đó (`ocr_fallback`).

## 3. Nhánh luật (PDF/DOCX)

1. **Đọc dòng**: PDF dùng `page.get_text("dict")` (span kèm font, size, bold, bbox). Các span vụn trên cùng một dòng được gộp
   lại (`_merge_same_row`). DOCX đọc mỗi đoạn thành một dòng, theo thứ tự tài liệu; ô bảng và text box được đọc tuần tự.
2. **Chuẩn hóa**: Unicode NFC, bỏ ký tự ẩn và ligature, chuẩn hóa bullet.
3. **Phân cột** (PDF): tìm khe dọc giữa các block theo tọa độ x, chỉ chấp nhận khe nằm trong `[0.25, 0.75]` bề rộng trang.
   Đọc hết cột trái rồi mới sang cột phải.
4. **Tìm tiêu đề**: dòng ngắn (≤ 7 từ), không kết thúc bằng dấu chấm, và có ít nhất một dấu hiệu định dạng (cỡ chữ lớn hơn
   cỡ thân bài, đậm, IN HOA, hoặc style Heading). Dòng đó phải khớp từ điển song ngữ trong `cvparse/sections.yaml`
   (so sánh sau khi bỏ dấu và lowercase, cho phép khớp mờ với ratio ≥ 0.85). Tiêu đề gộp như "Học vấn & Chứng chỉ"
   lấy nhãn của từ khóa đứng trước.
5. **Gán nhãn**: dòng từ tiêu đề này đến tiêu đề kế tiếp thuộc cùng section. Phần trước tiêu đề đầu tiên là HEADER, được
   tách tiếp thành NAME / JOB_TITLE / CONTACT / SUMMARY. Dòng chỉ chứa email/SĐT nằm lẫn trong section khác thì gán CONTACT.

Từ điển và mọi ngưỡng nằm trong YAML, không viết cứng trong code.

## 4. Nhánh mô hình (YOLO + OCR)

YOLO11s phát hiện 13 lớp section trên ảnh trang (render 300 DPI, `imgsz` 1024). Sau đó: lấy chữ (text layer hoặc OCR),
gán mỗi từ vào đúng một vùng (ưu tiên vùng nhỏ hơn khi các vùng lồng nhau), bó box theo chữ, xác định thứ tự đọc bằng
XY-cut, bỏ header/footer lặp lại, rồi nối các vùng cùng nhãn trong trang và qua trang.

## 5. Đầu ra chung

Mọi nhánh trả về cùng một cấu trúc: `[{section_label, heading_text, text, source, page, bbox}]`
(`bbox` rỗng với DOCX). Nhờ vậy NER, xuất Markdown, Match JD và RAG không cần biết CV đến từ nhánh nào.

## 6. Bằng chứng thực nghiệm

| | Nhánh luật | YOLO11s |
|---|---|---|
| Word agreement với nhãn GT, PDF test | **85,5%** | — |
| Line-level test: macro-F1 / line acc / word acc | **72,9 / 83,8 / 90,0** | 59,2 / 71,7 / 73,8 |
| Thời gian / trang | 60,8 ms (DOCX mẫu: 13–24 ms/CV) | 58,6 ms trên GPU RTX 3050 |
| Cần dữ liệu gán nhãn | Không (chỉ cần từ điển) | Có (200 CV train) |

DOCX tổng hợp (`scripts/make_test_docx.py`, gồm 3 kiểu: style Heading, bảng 2 cột, text box) đều được tách đúng 100% section
mà không cần LibreOffice. Trước khi sửa, pipeline phải chuyển DOCX sang PDF, nên không chạy được khi máy thiếu LibreOffice.

## 7. Hạn chế

- DOCX không có tọa độ, nên không vẽ được box. Thứ tự đọc của bảng phức tạp (ô gộp) dựa vào thứ tự XML.
- PDF có text layer nhưng thiếu dấu hiệu định dạng (mọi dòng cùng cỡ, không đậm) dễ bị bỏ sót tiêu đề.
  Hướng xử lý: bộ phân loại dòng học từ dữ liệu (`training/line_classifier.py`, chế độ hybrid).
- Từ điển tiêu đề cần cập nhật khi gặp cách đặt tiêu đề mới.
