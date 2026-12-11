# CV Section Parser – web demo

Web demo tách CV (PDF/DOCX) theo 9 class (bộ nhãn 2026-10: chứng chỉ, ngoại ngữ thuộc EDUCATION; dự án thuộc EXPERIENCE)
và so khớp CV với mô tả công việc (JD), chạy hoàn toàn trong trình duyệt.
Ba màn hình (nút ở góc phải trên): **Tách CV** (một CV), **Tìm ứng viên theo JD** và **Hỏi đáp RAG** (cả kho 290 CV đã tách).
Logic tách phần là bản TypeScript của `cvparse/pdf_layout.py` (`src/lib/cvparse.ts`, từ điển tiêu đề ở `src/lib/sections.ts`).

## Dùng ngay
Mở `dist/cv-section-parser.html` bằng Chrome/Edge. Không cần cài gì, không cần mạng (file ~36 MB vì nhúng sẵn mô hình YOLO).

## Mô hình YOLO gắn sẵn
Trang nhúng sẵn `models/v3/yolo26n_coco` (9 lớp, ONNX 10 MB) và onnxruntime-web; mô hình tự nạp khi mở trang (~1 giây).
Chọn mô hình này vì trên tập test v3 nó gần bằng yolo11s (mAP50-95 0,708 so với 0,718; line macro-F1 82,0 so với 81,2) mà nhẹ và nhanh gấp đôi.
- PDF/DOCX có chữ: mặc định "Tự động (luật)"; nút "Mô hình YOLO" chuyển sang box YOLO (~1,5 giây/trang, CPU). Mỗi bên giữ chỉnh sửa riêng;
  box YOLO kéo chỉnh, vẽ thêm, xóa, đổi class như box luật.
- Ảnh hoặc PDF scan: tự chạy YOLO (bản web chưa có OCR nên chữ trong box để trống).
- Mỗi trang render ảnh cạnh dài 1024, letterbox như Ultralytics; NMS theo class, conf 0,25, iou 0,7.

Đổi mô hình: bấm nút "YOLO: …" ở đầu trang và chọn file `.onnx` khác (mô hình 13 lớp cũ vẫn mở được, các lớp đã gộp được đổi tên).
Đổi mô hình gắn sẵn:

    yolo export model=models\v3\yolo26n_coco.pt format=onnx imgsz=1024   # (tại D:\Final) -> models\v3\yolo26n_coco.onnx
    copy ..\weights\v3\yolo26n_coco.onnx src\assets\yolo26n_coco.onnx   # rồi npm run bundle

Mô hình và file wasm được nhúng bằng plugin `inlineBinary` trong `vite.config.ts` (import `...?binary`).

Với DOCX, ảnh trong file không hiện trong ảnh trang đưa vào YOLO.

## So khớp JD
Tab "So khớp JD": dán JD (hoặc chọn 1 trong 10 JD mẫu ở `data/external/jd_samples`). JD chỉ là văn bản, không qua YOLO.
Điểm chung = tổng trọng số × điểm của 6 yếu tố như `match/match.yaml`: kỹ năng, nội dung (độ trùng từ JD với các phần JOB_TITLE,
SUMMARY, EXPERIENCE, SKILLS, EDUCATION; bản Python dùng embedding E5), số năm kinh nghiệm, chức danh, bằng cấp, ngoại ngữ.
HR sửa được trọng số (ô số điền sẵn, tự quy về 100%) và bấm vào kỹ năng của JD để đổi thường → quan trọng → bắt buộc
(`src/components/MatchControls.tsx`). Thanh ngang cho điểm từng yếu tố. Cập nhật từ điển kỹ năng và JD mẫu: `python scripts/make_match_data.py`.
Từ điển tiêu đề lấy từ `cvparse/sections.yaml`: `python scripts/make_sections.py`.

## Tìm ứng viên theo JD (cả kho CV)
Bản web của `python -m match.jd`: chọn JD mẫu hoặc dán JD, xếp hạng 290 CV đã tách theo cùng công thức điểm.
- Yếu tố nội dung có hai nguồn: "E5" là điểm embedding multilingual-E5 tính sẵn bằng Python cho JD mẫu (cần chạy
  `make_collection_data.py` không kèm `--no-e5`), "trùng từ" là độ trùng từ JD với hồ sơ CV, chuẩn hóa min-max trên toàn kho.
  Các yếu tố còn lại luôn tính trong trình duyệt, nên đổi trọng số hay kỹ năng quan trọng là thứ hạng đổi ngay.
- Mỗi ứng viên hiện kỹ năng khớp / thiếu, cờ "thiếu bắt buộc", cờ "gần trùng" (`match/similar.py`); bấm vào để xem điểm từng yếu tố và các phần của CV.
- Bảng bên trái là kết quả `python -m match.evaluate --proxy` (P@k, nDCG@k, MRR theo biến thể trọng số).

## Hỏi đáp RAG (cả kho CV)
Bản web của `python -m rag.rag`: 2.102 đoạn (mỗi section CV, đoạn dài được cắt) từ `outputs/rag/chunks.jsonl`.
- Truy xuất BM25 (k1 1,5, b 0,75), lọc theo "CV_n" và loại phần đoán từ câu hỏi; cho cùng top-5 với `CVIndex.search(mode="bm25")` trên cả 424 câu hỏi đánh giá.
  Bản web không có phần dense E5 (cần tải mô hình ~120 MB); theo `rag.evaluate` MRR là 0,780 (bm25+filters) so với 0,822 (hybrid+filters).
- Trả lời: trích xuất (đoạn CV + nguồn). Nếu máy chạy Ollama (`ollama pull qwen2.5:3b`), trang tự dùng mô hình đầu tiên ở `localhost:11434`
  để viết câu trả lời có trích nguồn [số]. Trang không thấy Ollama khi mở bằng `file://` thì đặt `set OLLAMA_ORIGINS=*` rồi chạy lại `ollama serve`.
- Bảng bên phải là kết quả `python -m rag.evaluate`.
- Câu hỏi "vị trí X cần kỹ năng gì" được trả lời từ bộ skill đa ngành (`data/external/skills/taxonomy.yaml`); câu "tìm ứng viên phù hợp vị trí X"
  được thêm kỹ năng cốt lõi của vị trí trước khi truy xuất.

Cập nhật dữ liệu kho CV sau khi tách lại CV hoặc build lại RAG (`python -m rag.rag --build`):

    ..\.venv\Scripts\python scripts/make_collection_data.py   # -> src/lib/collectionData.ts, rồi npm run bundle

## Chạy từ mã nguồn
Cần Node 18+.

    python scripts/make_samples.py   # tạo src/lib/samples.ts từ ..\CV (chạy một lần)
    npm install
    npm run dev        # http://localhost:5173
    npm run bundle     # build lại dist/cv-section-parser.html (cần python)
    npm run test -- ../CV/CV_108.pdf   # so kết quả JS, ghi test/js_out.json

## Các file chính
- `src/App.tsx`: giao diện (tải file, tag lọc class, sửa nhãn, kéo chỉnh box, tab JSON).
- `src/lib/cvparse.ts`: đọc PDF bằng pdf.js, DOCX bằng JSZip, tìm tiêu đề và gán class.
- `src/lib/yolo.ts`: nạp `.onnx`, letterbox 1024, giải mã đầu ra [1, 4+nc, N] và NMS. Thứ tự class giống `config.CLASS_NAMES` (9 lớp; mô hình 13 lớp cũ được gộp nhãn).
- `src/lib/match.ts`: so khớp CV–JD (bản TypeScript của `match/jd.py`): `matchCV` cho một CV, `rankCollection` cho cả kho; dữ liệu ở `src/lib/matchData.ts`.
- `src/lib/rag.ts`: hỏi đáp trên kho CV (bản TypeScript của `rag/rag.py`, BM25 + bộ lọc + Ollama tùy chọn).
- `src/lib/collectionData.ts`: kho CV sinh bởi `scripts/make_collection_data.py` (đoạn RAG, hồ sơ CV, xếp hạng E5 của JD mẫu, số liệu đánh giá).
- `src/components/CollectionViews.tsx`: hai màn hình "Tìm ứng viên theo JD" và "Hỏi đáp RAG".
- `src/lib/docxLayout.ts`: dàn trang DOCX bằng docx-preview rồi đo vị trí từng từ, để DOCX đi chung đường PDF (cột, bbox, kéo chỉnh box).
- `src/lib/samples.ts`: 3 CV mẫu nhúng base64.
- `src/components/ui/`: các component shadcn/ui.

Kéo chỉnh box sẽ lấy lại chữ theo các dòng có tâm nằm trong box mới (`textInBox`). DOCX nào không dàn trang được thì quay về đọc đoạn văn từ XML, khi đó không có box.
