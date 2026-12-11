"""Inline the Vite build (dist-v/) into one self-contained HTML file: dist/cv-section-parser.html."""
import glob
import os
import re
import shutil

h = open("dist-v/index.html", encoding="utf-8").read()
newest = lambda pat: max(glob.glob(pat), key=os.path.getmtime)
js = open(newest("dist-v/assets/*.js"), encoding="utf-8").read().replace("</script", "<\\/script")
css = open(newest("dist-v/assets/*.css"), encoding="utf-8").read()
h = re.sub(r'<script type="module" crossorigin src="[^"]+"></script>\s*', "", h)
h = re.sub(r'<link rel="stylesheet" crossorigin href="[^"]+">', lambda m: f"<style>{css}</style>", h)
h = h.replace("</body>", f'<script type="module">{js}</script>\n</body>').replace("�", "\\uFFFD")
os.makedirs("dist", exist_ok=True)
open("dist/cv-section-parser.html", "w", encoding="utf-8").write(h)
print(f"dist/cv-section-parser.html: {len(h) / 1e6:.1f} MB")
# onnxruntime-web loads its wasm next to the page (src/lib/yolo.ts falls back to the jsDelivr CDN)
shutil.copy(newest("dist-v/assets/ort-wasm-simd-threaded*.wasm"), "dist/ort-wasm-simd-threaded.wasm")
