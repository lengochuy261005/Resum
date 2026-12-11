# Sơ đồ hệ thống (Mermaid)

Các sơ đồ dưới đây xem được trực tiếp trong VS Code (Markdown Preview Mermaid), Typora, GitHub,
hoặc dán vào https://mermaid.live để xuất PNG/SVG cho báo cáo.

## 1. Kiến trúc tổng thể

```mermaid
flowchart LR
    IN[/"CV: PDF · DOCX · ảnh"/] --> R{"Điều hướng<br/>theo loại đầu vào"}
    R -->|DOCX| D["DocxReader<br/>style · bold · bảng · text box"]
    R -->|"PDF có text layer"| P["PdfReader<br/>span → dòng → cột"]
    R -->|"Ảnh / scan / PDF outline"| Y["YOLO11s layout<br/>+ OCR"]
    D --> S["SectionParser<br/>tiêu đề song ngữ (sections.yaml)"]
    P --> S
    Y --> PP["Hậu xử lý<br/>thứ tự đọc · nối trang"]
    S --> SEC[("Section chuẩn<br/>label · text · page · bbox")]
    PP --> SEC
    SEC --> RX["Regex<br/>email · SĐT · URL · ngày"]
    SEC --> NER["PhoBERT-CRF NER<br/>(nhãn yếu khi chưa có model)"]
    RX --> REC[("Bản ghi CV<br/>records.jsonl")]
    NER --> REC
    REC --> MD["Markdown chuẩn hóa"]
    REC --> M["Match JD<br/>E5 + kỹ năng + số năm + bằng cấp"]
    REC --> RAG["Hỏi đáp RAG<br/>E5 + BM25 → trả lời"]
    MD & M & RAG --> UI["Demo Gradio"]
```

## 2. Luồng điều hướng (chi tiết mức trang)

```mermaid
flowchart TD
    A["Tệp đầu vào"] --> B{"layout_mode = yolo?"}
    B -->|có| Y["Render ảnh → YOLO → lấy chữ"]
    B -->|"không (auto)"| C{"Đuôi tệp?"}
    C -->|.docx| DX["DocxReader + SectionParser<br/>source = docx_rules"]
    C -->|"ảnh"| Y
    C -->|.pdf| E["Duyệt từng trang"]
    E --> F{"page_has_text_layer?<br/>≥30 ký tự, ≤10% ký tự lỗi"}
    F -->|có| G["Dòng đã gán nhãn của SectionParser<br/>source = pdf_rules"]
    F -->|không| Y2["YOLO trên ảnh trang + OCR<br/>source = ocr"]
    Y --> H{"Trang có text layer?"}
    H -->|có| T["Chữ từ PDF;<br/>vùng rỗng → OCR crop"]
    H -->|không| O["OCR cả trang"]
    G & Y2 & T & O & DX --> Z["Nối vùng cùng nhãn, nối trang<br/>→ sections"]
```

## 3. Quy trình dữ liệu và gán nhãn

```mermaid
flowchart LR
    subgraph G1["Thu thập"]
      A1["~290 CV tiếng Việt<br/>(PDF)"] --> A2["Khử trùng lặp<br/>check_duplicate.py"]
    end
    subgraph G2["Layout (YOLO)"]
      A2 --> B1["Render PNG 300 DPI"]
      B1 --> B2["Label Studio<br/>1 task / CV, nhiều trang"]
      B2 -->|"ML backend gán trước bằng YOLO"| B2
      B2 --> B3["labelstudio_to_yolo.py"] --> B4["split_dataset.py<br/>chia theo CV: 200 / 25 / 26 (train/val/test)"]
      B4 --> B5["train.py YOLO11s<br/>seed 42"]
      B5 -->|"auto_retrain mỗi 20 task"| B2
    end
    subgraph G3["NER"]
      A2 --> C1["pdf_layout → section"]
      C1 --> C2["weak_label.py<br/>gán trước 9 loại thực thể"]
      C2 --> C3["Label Studio NER<br/>người sửa nhãn"]
      C3 --> C4["ner/train.py<br/>PhoBERT-CRF"]
      C4 -->|"ML backend dùng ner.pt"| C3
    end
```

## 4. Mô hình NER PhoBERT-CRF

```mermaid
flowchart TD
    S["Tiền tố section + văn bản<br/>vd: EDUCATION : Đại học Bách khoa ..."] --> W["Tách token theo từ / dấu câu<br/>(ner/data.py TOKEN_RE, đoạn ≤ 256 subword)"]
    W --> T["PhoBERT tokenizer (BPE)"]
    T --> E["PhoBERT encoder<br/>12 lớp, 768 chiều"]
    E --> F["Lấy vector subword đầu của mỗi từ"]
    F --> L["Linear → điểm emission cho nhãn BIO"]
    L --> C["CRF<br/>ma trận chuyển nhãn, Viterbi"]
    C --> O["B-/I-/O cho 9 loại:<br/>PERSON ADDRESS JOB_TITLE ORG SCHOOL<br/>DEGREE MAJOR SKILL CERT"]
```

## 5. So khớp CV – JD

```mermaid
flowchart LR
    JD["Văn bản JD"] --> J1["Trích kỹ năng (từ vựng chuẩn hóa)<br/>số năm tối thiểu · bậc học"]
    JD --> J2["E5 'query:'"]
    CV[("Bản ghi CV")] --> C1["Kỹ năng · số năm · bậc học"]
    CV --> C2["E5 'passage:' (cache)"]
    J2 & C2 --> S1["cosine → min-max"]
    J1 & C1 --> S2["độ phủ kỹ năng · độ đủ số năm · bằng cấp"]
    S1 & S2 --> SC["Điểm = Σ trọng số × thành phần<br/>(match.yaml)"]
    SC --> OUT["Top-k + giải thích<br/>kỹ năng khớp / thiếu"]
```

## 6. Hỏi đáp RAG

```mermaid
flowchart LR
    Q["Câu hỏi"] --> FL["Đoán bộ lọc<br/>CV_n · section"]
    Q --> D["E5 dense"]
    Q --> B["BM25"]
    IDX[("2102 chunk theo section<br/>tên + mã CV + section")] --> D & B
    D & B --> RRF["Reciprocal Rank Fusion"]
    FL --> RRF
    RRF --> K["Top-k đoạn"]
    K --> G{"Ollama chạy cục bộ?"}
    G -->|có| LLM["LLM cục bộ viết câu trả lời<br/>có trích nguồn [n]"]
    G -->|không| EX["Trả lời trích xuất<br/>đoạn văn + nguồn"]
```
