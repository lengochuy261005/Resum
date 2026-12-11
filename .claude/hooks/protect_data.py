"""PreToolUse hook: block edits to raw data and original annotations.

Reads the hook JSON from stdin; exits 2 (block, message on stderr) when
tool_input.file_path points inside a protected location.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # D:\Final
PROTECTED = [
    ROOT / "data" / "raw",  # cv, cv_moi, labelstudio_exports
    ROOT / "PNG",
    ROOT / "data" / "processed" / "yolo" / "v1" / "labels",
    ROOT / "data" / "processed" / "yolo" / "v1" / "split.json",
]


def norm(p: Path) -> str:
    # Windows paths are case-insensitive
    return os.path.normcase(str(p))


def is_under(path: Path, base: Path) -> bool:
    p, b = norm(path), norm(base)
    return p == b or p.startswith(b.rstrip("\\/") + os.sep)


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    tool_input = data.get("tool_input") or {}
    raw = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not raw:
        return 0
    path = Path(raw)
    if not path.is_absolute():
        path = Path(data.get("cwd") or ROOT) / path
    path = path.resolve()
    for base in PROTECTED:
        if is_under(path, base.resolve()):
            rel = base.relative_to(ROOT)
            print(f"Chặn: {path} nằm trong {rel}, là dữ liệu/annotation gốc, không được sửa hay ghi đè. "
                  f"Ghi kết quả vào thư mục mới (ví dụ outputs\\).", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
