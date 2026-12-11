# Hướng dẫn chạy (tái lập kết quả)

Môi trường: Windows, `D:\Final\.venv\Scripts\activate`, chạy từ thư mục `D:\Final`. Seed mặc định 42.
Khi GPU đang train, đặt `set EMBED_DEVICE=cpu` để bộ mã hóa E5 (Match JD, RAG) chạy trên CPU.

## 1. Layout

```bat
python -m training.eval_pdf_rules                       :: nhánh luật PDF: word agreement test/val
python training\train.py --mode scratch --arch yolo11s --epochs 300 --batch 4 --imgsz 1024 --device 0 --seed 42 ^
       --name cv_layout_yolo_v2 --save-as models/layout_yolo_v2.pt
:: log + tham số của lần train đã báo cáo: experiments\cv_layout_yolo_v2\train.log, train_args.json
python training\evaluate.py --models v2=models\layout_yolo_v2.pt   :: mAP50, mAP50-95 trên test
python -m training.line_classifier > experiments\line_classifier_v2\train.log  :: luật vs YOLO vs bộ phân loại dòng (mặc định models\layout_yolo_v2.pt)
python -m training.audit_labels export                  :: xuất dòng để soát nhãn -> outputs\audit\audit.csv
```

## 2. Bản ghi CV và Markdown

```bat
python -m cvparse.structure data/raw/cv --out outputs\records\records_weak.jsonl --md-dir outputs\markdown --weak
:: khi đã có NER: thay --weak bằng --ckpt experiments\ner\phobert_crf\best.pt
```

## 3. NER

```bat
python -m ner.weak_label --cv-dir data/raw/cv --out outputs\ner_weak\ner_tasks_prelabeled.json   :: nhãn yếu để import Label Studio
:: Label Studio: Settings > Labeling Interface = ner\label_config.xml; import file trên; sửa nhãn; export JSON
python -m ner.train --export labelstudio\ner_export.json --model vinai/phobert-base-v2 --out experiments\ner\phobert_crf
python -m ner.train ... --no-crf        :: ablation softmax
```

## 4. Match JD

```bat
python -m match.jd --jd-dir data\external\jd_samples --top 10    :: kết quả -> outputs\match\<jd>.json
python -m match.evaluate --make-template 20             :: chấm relevance 0/1/2 trong outputs\match\relevance_template.csv
python -m match.evaluate --labels outputs\match\relevance.csv
python -m match.evaluate --proxy                        :: nhãn proxy theo chức danh (chỉ để so sánh biến thể)
```

## 5. RAG

```bat
python -m rag.rag --build                               :: chunk + embedding -> outputs\rag\
python -m rag.rag "Ứng viên nào biết Photoshop?"
python -m rag.evaluate                                  :: 424 câu tự sinh -> outputs\rag\eval.json
```
Muốn có câu trả lời sinh bằng LLM: cài và chạy Ollama cục bộ (ví dụ `ollama pull qwen2.5:3b`). Nếu không, hệ thống trả lời trích xuất.

## 6. Demo và tự kiểm tra

```bat
python app\demo_gradio.py                               :: http://127.0.0.1:7860
for %m in (cvparse.structure cvparse.regex_fields cvparse.pdf_layout ner.weak_label match.metrics match.jd rag.rag) do python -m %m
python scripts\make_test_docx.py                        :: 3 DOCX tổng hợp để thử nhánh DOCX -> outputs\tests\docx_test\
```
