"""Self-check for sub-sections inside merged sections (sections.yaml `subsections`).

    python scripts/check_subsections.py [data/raw/cv/CV_7.pdf ...]
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvparse.pdf_layout import SectionParser, SectionRules  # noqa: E402

r = SectionRules.from_yaml()
# rules branch: the heading carried by each line decides
assert r.subsections_for("EDUCATION", [("Học vấn", "Cử nhân Kinh tế"), ("Chứng chỉ", "Đào tạo An toàn bay"),
                                       ("Ngoại ngữ", "Tiếng Anh giao tiếp")]) == ["degree", "certification", "language"]
# combined heading stays default; IELTS line is tagged on its own; "Cao đẳng Ngoại ngữ" is a degree
assert r.subsections_for("EDUCATION", [("Học vấn & Chứng chỉ", "Cao đẳng Ngoại ngữ"),
                                       ("Học vấn & Chứng chỉ", "IELTS 7.0")]) == ["degree", "certification"]
# YOLO / OCR branch: no heading, a short sub-heading line inside the region switches
assert r.subsections_for("EXPERIENCE", [("", "KINH NGHIỆM"), ("", "Công ty ABC, nhân viên kinh doanh"),
                                        ("", "DỰ ÁN"), ("", "Website bán hàng")]) == ["work", "work", "project", "project"]
assert r.subsections_for("SKILLS", [("", "Python")]) == [""]
print("subsections_for: OK")

for pdf in sys.argv[1:]:
    secs = SectionParser().parse(pdf)
    print(pdf, Counter((s["section_label"], s["subsection"]) for s in secs if s["subsection"]))
