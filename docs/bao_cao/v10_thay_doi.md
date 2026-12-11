# Báo cáo khóa luận v10: thay đổi so với v9 (07/12/2026)

- Tệp: `Bao-cao-khoa-luan-trich-xuat-CV-v10.docx` và `.pdf`, dài 107 trang (v9: 108 trang). v9 giữ nguyên, không sửa.
- Cách tạo lại:
  1. `python docs/bao_cao/scripts/build_v10.py`
  2. `update_fields.ps1`
- Các phép đo mới chỉ là suy luận, không huấn luyện mô hình nào. Kết quả ghi vào các thư mục mới:
  - `outputs/report_20261207/ner_no249/` (`run.py`, `results.json`)
  - `outputs/report_20261207/layout_clean/` (`run.py`, `results.json`, `results.md`)
  - `outputs/figures/report_v10_20261207/` (`plot_v10.py`, Hình 5.2 và 5.3)

## 1. Số liệu mới so với số cũ

**NER khi bỏ CV_249** (tập test còn 35 CV, 556 thực thể; F1 strict, %)

| Mô hình | Đủ 36 CV | Bỏ CV_249 |
|---|---|---|
| seed 42 | 89,7 | 89,6 |
| seed 1 | 87,9 | 87,8 |
| seed 2 | 88,9 | 88,7 |
| **Trung bình 3 seed** | **88,8** | **88,7** |
| [TK] (mô hình triển khai) | 89,8 | 89,7 |

Ba run theo seed được huấn luyện trước khi đổi sang tiền tố section đã gộp nhãn. Vì vậy mình chấm chúng với tiền tố chưa gộp, như lúc huấn luyện. Script kiểm tra (assert) rằng F1 trên đủ 36 CV khớp đúng với log huấn luyện.

**Layout trên 23 CV test không chung mẫu với tập train** (bỏ CV_5, 47, 105, 118, 129, 226; còn 1.254 dòng; macro-F1, %)

| Pipeline | Đủ 29 CV | 23 CV sạch | Chênh lệch |
|---|---|---|---|
| P1 Luật | 69,3 | 72,5 | +3,2 |
| P2 YOLO26n | 82,0 | 81,7 | −0,3 |
| P2' YOLO11s (COCO) | 81,2 | 80,1 | −1,1 |
| YOLO11s (khởi tạo YOLO v2) | 74,3 | 73,5 | −0,8 |
| YOLO11s (khởi tạo DocLayNet) | 75,8 | 75,4 | −0,4 |
| P3a YOLO11s + PhoBERT | 79,8 | 79,0 | −0,8 |
| PhoBERT theo dòng | 75,3 | 74,5 | −0,8 |
| P1' Luật + BiGRU | 79,1 | chưa đo | |
| P3b YOLO + LayoutLMv3 | 84,8 | chưa đo | |

- Mọi chênh lệch đều nằm trong khoảng tin cậy.
- P1' và P3b chưa đo được vì mô hình BiGRU và LayoutLMv3 của lần chạy 03/11 không được lưu. Muốn đo phải huấn luyện lại, đang chờ minh đồng ý.
- Cột "Đủ 29 CV" là lần chấm lại hôm nay bằng các mô hình đã lưu:
  - YOLO khớp với v9.
  - Bộ luật và PhoBERT lệch 0,1 điểm.
  - P3a lệch 0,7 điểm (80,5 → 79,8).

**P3b chọn theo val**

| | Cũ (v9) | Mới (v10) |
|---|---|---|
| Cách chọn | detector có mAP cao nhất trên test (YOLO11s COCO) | tổ hợp có macro-F1 cao nhất trên val (YOLO11s khởi tạo YOLO v2, val 86,0) |
| Test macro-F1 [CI 95%] | 84,5 [76,8; 92,0] | 84,8 [77,2; 92,2] |
| Acc. dòng | 93,3 | 93,5 |
| Acc. từ | 94,1 | 94,4 |
| Δ so với luật | +15,3 [+4,6; +24,0] | +15,6 [+5,0; +24,1] |
| ms/trang | 612 | 604 |

Số 84,5 vẫn được giữ trong ghi chú của Bảng 5.9. Ghi chú này cũng cho biết: nếu chọn P2' theo val thì sẽ được YOLO11s khởi tạo DocLayNet, đạt 75,8 trên test.

## 2. Thay đổi trong văn bản

**Chương 5**
- Các mục 5.3, 5.4 (kể cả 5.4.1) và 5.11 chuyển sang **Phụ lục D** mới, gồm D.1 đến D.4, với Bảng D.1–D.5 và Hình D.1–D.2. Phụ lục D có đoạn mở đầu riêng.
- Đánh số lại:
  - Mục 5.5–5.10 thành 5.3–5.8; mục 5.12 thành 5.9.
  - Bảng 5.5–5.16 thành 5.2–5.12.
  - Hình 5.3–5.7 thành 5.1–5.5.
  - Mọi tham chiếu trong toàn văn bản được đổi theo, kể cả Chương 1, Chương 4, Chương 7 và Phụ lục B. Script dò tất cả tham chiếu "Mục/Bảng/Hình 5.x" và không còn tham chiếu nào bị sót.
- **Bảng 5.10 mới**: kết quả trên 23 CV sạch, kèm đoạn diễn giải.
- Đoạn "Hai điều cần lưu ý" viết lại theo kết quả mới.
- **Mục 5.4 (NER)**: thêm đoạn về ảnh hưởng của CV_249.
- **Bảng 5.9**: dòng P3b thay bằng tổ hợp chọn theo val. Ghi chú bên dưới bảng viết lại.
- Các chỗ khác dùng số P3b cũng được cập nhật: Bảng 5.4 (thời gian), Bảng 5.5 (ưu và nhược điểm), Mục 5.7 (Acc. từ 94,4%), đoạn về F1 hộp, và đoạn so sánh LayoutLMv3 với PhoBERT.
- **Hình 5.2 và 5.3** vẽ lại với P3b mới (`plot_v10.py`, không sửa `plot_v3.py`).

**Các phần khác**
- Tóm tắt, Abstract, Chương 1 (ba kết quả chính, đóng góp số 3), phần tóm tắt câu hỏi nghiên cứu ở đầu Chương 5, và Chương 7 (7.1 và 7.2) đều dùng số P3b mới. Các phần này cũng nêu kết quả trên 23 CV sạch và kết quả NER khi bỏ CV_249.
- 7.2: sửa câu sai chiều ở v9 ("có thể cao hơn" → "có thể thấp hơn trên CV có bố cục mới"). Đoạn về rò rỉ dữ liệu được viết lại kèm số đo.
- 4.3: đoạn về rò rỉ CV_249 nay có số đo, thay cho câu "ghi ở phần hạn chế".
- 4.10: "năm JD mẫu" → "mười JD mẫu". Web demo có 10 JD trong `matchData.ts`.
- 3.8: công thức (3.2) viết gọn thành s(R,J) = (1 − 0,5·n_miss/n_req) · Σ_k w_k s_k, nằm trên một dòng. Các trọng số vẫn ghi ở từng gạch đầu dòng, và có thêm câu định nghĩa w_k.
- Phụ lục B: thêm 3 lệnh tái lập mới.

## 3. Còn mở

- **P1' và P3b trên 23 CV sạch**: cần huấn luyện lại BiGRU (khoảng 4 phút trên CPU) và LayoutLMv3 (khoảng 28 phút trên GPU), đang chờ minh đồng ý. `build_v10.py` sẽ tự đọc `outputs/report_20261207/layout_clean_refit/results.json` nếu tệp này có.
- **Số trang** chỉ giảm từ 108 xuống 107, vì các vòng thí nghiệm 13 và 11 lớp được chuyển sang phụ lục chứ không bị xóa. Phần chính ngắn hơn 8 trang: Chương 5 từ 26 trang còn 18 trang, và Tài liệu tham khảo bắt đầu ở trang 95 thay vì trang 103.
- Vẫn còn từ v9:
  - các ô giữ chỗ: mục 4.1 (xin phép dùng CV thật), mục 2.3, mục 6.1 và 6.2, trang bìa, lời cảm ơn;
  - thời gian chạy trên CPU cần đo lại;
  - nhãn JD do người chấm.
