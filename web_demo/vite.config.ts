import fs from "fs";
import path from "path";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

/** `import url from "x.onnx?binary"` -> base64 data URL, so the single-file build carries the YOLO model and
 *  the onnxruntime wasm (Vite's own `?inline` does not handle .onnx / .wasm). */
function inlineBinary(): Plugin {
  const SUFFIX = "?binary";
  return {
    name: "inline-binary",
    enforce: "pre",
    async resolveId(id, importer) {
      if (!id.endsWith(SUFFIX)) return null;
      const r = await this.resolve(id.slice(0, -SUFFIX.length), importer, { skipSelf: true });
      return r ? `\0${r.id}${SUFFIX}` : null;
    },
    load(id) {
      if (!id.startsWith("\0") || !id.endsWith(SUFFIX)) return null;
      const file = id.slice(1, -SUFFIX.length);
      return `export default "data:application/octet-stream;base64,${fs.readFileSync(file).toString("base64")}";`;
    },
  };
}

export default defineConfig({
  plugins: [inlineBinary(), react()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },
});
