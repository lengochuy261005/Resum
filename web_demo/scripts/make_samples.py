"""Write src/lib/samples.ts: embeds three CVs from ../CV as base64 so the demo opens with a real parse."""
import base64
from pathlib import Path

CV_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "cv"  # D:\Final\CV
SAMPLES = [("CV_108", "2 cột, tên 2 dòng"), ("CV_152", "Heading gộp, chứng chỉ"), ("CV_71", "Heading nằm bên trái nội dung")]

rows = [
    f'  {{ name: "{name}", note: "{note}", b64: "{base64.b64encode((CV_DIR / f"{name}.pdf").read_bytes()).decode()}" }},'
    for name, note in SAMPLES
]
out = Path(__file__).resolve().parents[1] / "src" / "lib" / "samples.ts"
out.write_text(
    "// Sample CVs from the val/test split (D:\\Final\\CV), embedded so the demo opens with a real parse.\n"
    "export const SAMPLES: { name: string; note: string; b64: string }[] = [\n" + "\n".join(rows) + "\n];\n",
    encoding="utf-8",
)
print(f"{out}: {out.stat().st_size // 1024} KB")
