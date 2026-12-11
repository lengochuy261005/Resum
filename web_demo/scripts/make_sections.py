"""Write src/lib/sections.ts from cvparse/sections.yaml (run from web_demo/): python scripts/make_sections.py"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load((ROOT / "cvparse" / "sections.yaml").read_text(encoding="utf-8"))
out = Path(__file__).resolve().parents[1] / "src" / "lib" / "sections.ts"
out.write_text("// Generated from cvparse/sections.yaml by scripts/make_sections.py — keep in sync with the Python parser.\n"
               f"export const SECTIONS = {json.dumps(cfg, ensure_ascii=False, indent=1)};\n", encoding="utf-8")
print(out)
