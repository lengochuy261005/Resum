"""PreToolUse hook (Write): block creating new loose files in the project root.

Exits 2 when the target's parent is exactly the project root, the file does not
exist yet, and its name is not on the allow list.
"""
import fnmatch
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # D:\Final
ALLOWED = ["README.md", "CLAUDE.md", "config.py", "requirements*.txt", ".gitignore"]


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    raw = (data.get("tool_input") or {}).get("file_path")
    if not raw:
        return 0
    path = Path(raw)
    if not path.is_absolute():
        path = Path(data.get("cwd") or ROOT) / path
    path = path.resolve()
    if os.path.normcase(str(path.parent)) != os.path.normcase(str(ROOT.resolve())):
        return 0
    if path.exists():
        return 0
    if any(fnmatch.fnmatch(path.name.lower(), pat.lower()) for pat in ALLOWED):
        return 0
    print(f"Chặn: không tạo file mới '{path.name}' ở gốc {ROOT}. Đặt vào thư mục phù hợp "
          f"(scripts\\, docs\\, data\\, outputs\\ ...). Gốc chỉ cho phép: {', '.join(ALLOWED)}.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
