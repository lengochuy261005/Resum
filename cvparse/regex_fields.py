"""Fixed-format fields by regex, kept out of the NER tag set (Ngo, Two-Phase CV).

    find_fields("Email: a@b.vn | 0903 414 848") -> [("EMAIL", 7, 13, "a@b.vn"), ("PHONE", 16, 28, ...)]
"""
from __future__ import annotations

import re

PATTERNS = {
    # a narrow contact column often wraps an address: "abc@g\nmail.com", "facebook.co\nm/name";
    # the continuation is accepted only where it cannot be an ordinary next line
    # OCR also breaks the dot before a common TLD into a space ("abc@gmail com", "abc@gmail .com")
    "EMAIL": r"[\w.+-]+ ?@[\w-]+(?:\n[\w-]*)?(?:\.[\w-]+| ?\. ?(?=(?:com|vn|net|org|edu|io)\b)[\w-]+| (?=(?:com|vn|net|org|edu|io)\b)[\w-]+)+",
    "URL": (r"(?:https?://|www\.)\S+(?:\n(?=[a-z0-9][^\s/]*/)\S+)?"
            r"|\b(?:linkedin\.com|github\.com|behance\.net)/\S+"),
    # VN mobile/landline: +84 / 84 / 0 then 8-10 digits, with optional . - space separators
    "PHONE": r"(?<![\w.])(?:\+?84|0)(?:[ .-]?\d){8,10}(?!\d)",
    # 09/2027, 2020 - 2024, 2030-nay, Tháng 3 năm 2021 – Hiện tại
    "DATE": (r"(?i)(?:(?:tháng\s*)?\d{1,2}\s*(?:/|năm)\s*)?(?:19|20)\d{2}"
             r"(?:\s*[-–—~]\s*(?:(?:tháng\s*)?\d{1,2}\s*(?:/|năm)\s*)?(?:(?:19|20)\d{2}"
             r"|nay|hiện\s*(?:tại|nay)|present|now))?"),
}
_COMPILED = [(label, re.compile(p)) for label, p in PATTERNS.items()]


def find_fields(text: str) -> list[tuple[str, int, int, str]]:
    """Non-overlapping matches; earlier labels in PATTERNS win (EMAIL before URL...)."""
    taken: list[tuple[int, int]] = []
    out = []
    for label, rx in _COMPILED:
        for m in rx.finditer(text):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            taken.append((s, e))
            v = m.group().replace("\n", "").rstrip(".,;)")
            if label == "EMAIL":  # undo OCR spacing: "abc @gmail com" -> "abc@gmail.com"
                user, dom = v.split("@", 1)
                v = user.strip() + "@" + re.sub(r" *\. *| +", ".", dom)
            out.append((label, s, e, v))
    return sorted(out, key=lambda x: x[1])


def _selfcheck() -> None:
    got = {(lab, txt) for lab, _, _, txt in find_fields(
        "Email: hello@reallygreatsite.com | ĐT: +84 912 345 678 | www.reallygreatsite.com "
        "| 0903414848 | 09/2027 – 05/2028 | 2030-nay | linkedin.com/in/name")}
    assert ("EMAIL", "hello@reallygreatsite.com") in got, got
    assert ("PHONE", "+84 912 345 678") in got, got
    assert ("PHONE", "0903414848") in got, got
    assert ("URL", "www.reallygreatsite.com") in got, got
    assert ("URL", "linkedin.com/in/name") in got, got
    assert ("DATE", "09/2027 – 05/2028") in got, got
    assert ("DATE", "2030-nay") in got, got
    wrapped = {(lab, txt) for lab, _, _, txt in find_fields(
        "nguyenvana2001@g\nmail.com\nhttps://www.facebook.co\nm/nguyenvana\nThanh Xuân, Hà Nội\n"
        "a@b.vn\nTP.HCM\nhttps://github.com/x\nThanh Xuân")}
    assert ("EMAIL", "nguyenvana2001@gmail.com") in wrapped, wrapped
    assert ("URL", "https://www.facebook.com/nguyenvana") in wrapped, wrapped
    assert ("EMAIL", "a@b.vn") in wrapped and ("URL", "https://github.com/x") in wrapped, wrapped
    ocr = {txt for lab, _, _, txt in find_fields(
        "hello@reallygreatsite com\ntranthib@gmail .com\nabc @gmail.com\nmail me@home now") if lab == "EMAIL"}
    assert ocr == {"hello@reallygreatsite.com", "tranthib@gmail.com", "abc@gmail.com"}, ocr
    assert not any(lab == "PHONE" for lab, *_ in find_fields("IELTS 7.5, GPA 3.6/4.0")), "false phone"


if __name__ == "__main__":
    _selfcheck()
    print("regex_fields ok")
