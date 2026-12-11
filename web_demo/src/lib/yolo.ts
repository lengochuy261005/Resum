// YOLO layout detection in the browser with onnxruntime-web (CPU / wasm).
// Model: `yolo export model=best.pt format=onnx imgsz=1024` -> input [1,3,1024,1024], output [1, 4+nc, N] (no NMS).
import * as ort from "onnxruntime-web/wasm";
import type { Box } from "@/lib/cvparse";
// Built-in model and runtime, inlined as data URLs so the single HTML file runs YOLO offline (also from file://):
// models/v5/yolo11s_coco.pt exported with `yolo export format=onnx imgsz=1024` (9 classes, 38 MB).
// v5 test set (1153-CV ProjectGop data): mAP50-95 0.724 (old v3 models 0.41). Previous built-in: v3 yolo26n_coco.
import builtinModelUrl from "@/assets/yolo11s_v5.onnx?binary";
import builtinWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?binary";
export const BUILTIN_MODEL = "yolo11s_coco (v5)";

// Same order as config.CLASS_NAMES in D:\Final (YOLO class ids): 9 classes since the 2026-10 relabel
export const YOLO_NAMES = ["NAME", "CONTACT", "SUMMARY", "EDUCATION", "EXPERIENCE", "SKILLS", "ACHIEVEMENT", "OTHER", "JOB_TITLE"];
// older 13-class models (layout_yolo_v2) still load: their extra classes are merged (config.LABEL_MERGE)
const RAW_NAMES = ["NAME", "CONTACT", "SUMMARY", "EDUCATION", "EXPERIENCE", "SKILLS",
  "CERTIFICATION", "PROJECT", "ACHIEVEMENT", "LANGUAGE", "REFERENCE", "OTHER", "JOB_TITLE"];
const MERGE: Record<string, string> = { CERTIFICATION: "EDUCATION", LANGUAGE: "EDUCATION", PROJECT: "EXPERIENCE", REFERENCE: "OTHER" };
export const IMGSZ = 1024; // must match training (config.IMGSZ)
const WASM = "ort-wasm-simd-threaded.wasm";
const CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/";

export type Det = { label: string; score: number; box: Box }; // box in source-image pixels [x0,y0,x1,y1]

async function wasmBinary(): Promise<ArrayBuffer> {
  // inlined copy first, then next to the page (local build / artifact file), then the CDN
  for (const url of [builtinWasmUrl, WASM, CDN + WASM]) {
    try { const r = await fetch(url); if (r.ok) return await r.arrayBuffer(); } catch { /* try next */ }
  }
  throw new Error(`không tải được ${WASM}`);
}

export async function loadYolo(model: Uint8Array): Promise<ort.InferenceSession> {
  ort.env.wasm.numThreads = 1; // no cross-origin isolation in artifacts -> no SharedArrayBuffer
  if (!ort.env.wasm.wasmBinary) ort.env.wasm.wasmBinary = await wasmBinary();
  return ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
}

/** The model bundled with the page (see BUILTIN_MODEL). */
export async function loadBuiltinYolo(): Promise<ort.InferenceSession> {
  return loadYolo(new Uint8Array(await (await fetch(builtinModelUrl)).arrayBuffer()));
}

/** Letterbox like Ultralytics: keep aspect, pad with gray 114, centred. */
function letterbox(src: HTMLCanvasElement) {
  const r = Math.min(IMGSZ / src.width, IMGSZ / src.height);
  const w = Math.round(src.width * r), h = Math.round(src.height * r);
  const dx = (IMGSZ - w) / 2, dy = (IMGSZ - h) / 2;
  const c = document.createElement("canvas");
  c.width = c.height = IMGSZ;
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.fillStyle = "rgb(114,114,114)";
  g.fillRect(0, 0, IMGSZ, IMGSZ);
  g.drawImage(src, Math.round(dx - 0.1), Math.round(dy - 0.1), w, h);
  const px = g.getImageData(0, 0, IMGSZ, IMGSZ).data, n = IMGSZ * IMGSZ;
  const t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { t[i] = px[4 * i] / 255; t[n + i] = px[4 * i + 1] / 255; t[2 * n + i] = px[4 * i + 2] / 255; }
  return { tensor: new ort.Tensor("float32", t, [1, 3, IMGSZ, IMGSZ]), r, dx: Math.round(dx - 0.1), dy: Math.round(dy - 0.1) };
}

const iou = (a: Box, b: Box) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const i = w * h;
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
};

/** Decode raw [1, 4+nc, N] (or end2end [1, N, 6]) and run per-class NMS (Ultralytics defaults conf 0.25, iou 0.7). */
export function decode(out: ort.Tensor, conf = 0.25, iouThr = 0.7): { label: string; score: number; box: Box }[] {
  const d = out.data as Float32Array, [, a, b] = out.dims as number[];
  const dets: { cls: number; score: number; box: Box }[] = [];
  if (b === 6 && a !== 4 + YOLO_NAMES.length) { // end2end export: x0,y0,x1,y1,score,cls
    for (let i = 0; i < a; i++) if (d[i * 6 + 4] >= conf) dets.push({ cls: d[i * 6 + 5], score: d[i * 6 + 4], box: [d[i * 6], d[i * 6 + 1], d[i * 6 + 2], d[i * 6 + 3]] });
  } else {
    const nc = a - 4;
    for (let i = 0; i < b; i++) {
      let cls = 0, s = -1;
      for (let c = 0; c < nc; c++) { const v = d[(4 + c) * b + i]; if (v > s) { s = v; cls = c; } }
      if (s < conf) continue;
      const cx = d[i], cy = d[b + i], w = d[2 * b + i], h = d[3 * b + i];
      dets.push({ cls, score: s, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] });
    }
    dets.sort((p, q) => q.score - p.score);
    for (let i = 0; i < dets.length; i++) // ponytail: O(n²) NMS, fine for a few hundred candidates per page
      for (let j = dets.length - 1; j > i; j--)
        if (dets[j].cls === dets[i].cls && iou(dets[i].box, dets[j].box) > iouThr) dets.splice(j, 1);
  }
  const names = (b === 6 ? 0 : a - 4) === RAW_NAMES.length ? RAW_NAMES : YOLO_NAMES;
  return dets.map(x => { const n = names[x.cls] ?? "OTHER"; return { label: MERGE[n] ?? n, score: x.score, box: x.box }; });
}

/** Detect on a rendered page; boxes come back in the canvas' pixel space. */
export async function detect(sess: ort.InferenceSession, img: HTMLCanvasElement, conf = 0.25): Promise<Det[]> {
  const { tensor, r, dx, dy } = letterbox(img);
  const res = await sess.run({ [sess.inputNames[0]]: tensor });
  return decode(res[sess.outputNames[0]], conf).map(x => {
    const [x0, y0, x1, y1] = x.box.map((v, k) => (v - (k % 2 ? dy : dx)) / r);
    const clamp = (v: number, m: number) => Math.max(0, Math.min(m, v));
    return { ...x, box: [clamp(x0, img.width), clamp(y0, img.height), clamp(x1, img.width), clamp(y1, img.height)] as Box };
  });
}
