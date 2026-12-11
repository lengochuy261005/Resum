import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
// Run the pdf.js worker in-page (artifacts cannot load worker URLs): pdf.js uses
// globalThis.pdfjsWorker as its main-thread worker when present.
import * as pdfjsWorker from "pdfjs-dist/build/pdf.worker.mjs";
(globalThis as { pdfjsWorker?: unknown }).pdfjsWorker = pdfjsWorker;
import JSZip from "jszip";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { CLASSES, type Box, findFields, readDocx, readPdf, sectionsFromLines, textInBox, type Line, type PdfPageInfo, type Section } from "@/lib/cvparse";
import { SAMPLES } from "@/lib/samples";
import { layoutDocx } from "@/lib/docxLayout";
import { BUILTIN_MODEL, IMGSZ, detect, loadBuiltinYolo, loadYolo } from "@/lib/yolo";
import { matchCV, type Weights } from "@/lib/match";
import { FactorBars, SkillPicker, WeightEditor, defaultPercents, pct as matchPct } from "@/components/MatchControls";
import { MATCH } from "@/lib/matchData";
import { JdRankView, RagView } from "@/components/CollectionViews";

const COLORS: Record<string, string> = {
  NAME: "#c2185b", JOB_TITLE: "#8e24aa", CONTACT: "#0277bd", SUMMARY: "#00838f", EDUCATION: "#2e7d32",
  EXPERIENCE: "#e64a19", SKILLS: "#6d4c41", CERTIFICATION: "#d81b60", PROJECT: "#3949ab",
  ACHIEVEMENT: "#b28704", LANGUAGE: "#00897b", REFERENCE: "#7b1fa2", OTHER: "#607d8b",
};
const VI: Record<string, string> = {
  NAME: "Họ tên", JOB_TITLE: "Vị trí ứng tuyển", CONTACT: "Liên hệ", SUMMARY: "Giới thiệu", EDUCATION: "Học vấn",
  EXPERIENCE: "Kinh nghiệm", SKILLS: "Kỹ năng", CERTIFICATION: "Chứng chỉ", PROJECT: "Dự án",
  ACHIEVEMENT: "Thành tích", LANGUAGE: "Ngoại ngữ", REFERENCE: "Người tham chiếu", OTHER: "Khác",
};

// orig === "" marks a box the user drew; deleted boxes stay in state so "Hoàn tác" can bring them back
type Sec = Section & { id: number; orig: string; origBox: Box | null; origText: string; deleted?: boolean; score?: number };
const moved = (s: Sec) => String(s.bbox) !== String(s.origBox);
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Doc = { name: string; kind: "pdf" | "docx" | "image"; pages: PdfPageInfo[]; pdf?: any; lines?: Line[]; pageEls?: HTMLElement[]; img?: string };
// Routing: no copyable text on any page (scanned PDF, photo of a CV) -> YOLO; otherwise the rule parser
const isScan = (d: Doc) => d.pages.length > 0 && d.pages.every(p => !p.hasText);
const IMG_RE = /\.(png|jpe?g|webp|bmp)$/i;
// Top-level screens: one CV (parse) or the whole parsed collection (JD ranking, RAG)
type View = "parse" | "jd" | "rag";
const VIEWS: [View, string, string][] = [
  ["parse", "Tách CV", "PDF, DOCX hoặc ảnh · app tự chọn cách xử lý · file không rời khỏi máy bạn"],
  ["jd", "Tìm ứng viên theo JD", "Xếp hạng toàn bộ kho CV đã tách theo một mô tả công việc"],
  ["rag", "Hỏi đáp RAG", "Hỏi bằng tiếng Việt trên kho CV đã tách, kèm nguồn trích dẫn"],
];

const b64ToBytes = (b64: string) => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
type Source = "rule" | "yolo";

/** Page as an image whose long side is IMGSZ: pdf.js for PDF, SVG foreignObject for laid-out DOCX pages. */
async function rasterPage(doc: Doc, page: number, styleHost: HTMLElement): Promise<HTMLCanvasElement> {
  const info = doc.pages[page], k = IMGSZ / Math.max(info.width, info.height);
  const c = document.createElement("canvas");
  c.width = Math.round(info.width * k); c.height = Math.round(info.height * k);
  const g = c.getContext("2d")!;
  g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);
  if (doc.img) {
    const im = new Image(); im.src = doc.img; await im.decode();
    g.drawImage(im, 0, 0, c.width, c.height);
    return c;
  }
  if (doc.pdf) {
    const p = await doc.pdf.getPage(page + 1);
    await p.render({ canvasContext: g, viewport: p.getViewport({ scale: k }) }).promise;
    return c;
  }
  // ponytail: images inside the DOCX (blob: URLs) do not load inside an SVG image, so photos come out blank
  const el = doc.pageEls![page], css = [...styleHost.querySelectorAll("style")].map(x => x.textContent).join("\n");
  const w = el.offsetWidth || info.width / 0.75, h = el.offsetHeight || info.height / 0.75;
  const html = new XMLSerializer().serializeToString(el);
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}"><foreignObject width="100%" height="100%"><div xmlns="http://www.w3.org/1999/xhtml"><style>${css.replace(/</g, "&lt;")}</style>${html}</div></foreignObject></svg>`;
  const img = new Image();
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  await img.decode();
  g.drawImage(img, 0, 0, c.width, c.height);
  return c;
}

export default function App() {
  const [view, setView] = useState<View>("parse");
  const [doc, setDoc] = useState<Doc | null>(null);
  const [secs, setSecs] = useState<Sec[]>([]);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [active, setActive] = useState<number | null>(null);
  const [page, setPage] = useState(0);
  const [status, setStatus] = useState<{ kind: "idle" | "busy" | "error" | "warn"; msg: string }>({ kind: "busy", msg: "Đang đọc CV mẫu…" });
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const measureHost = useRef<HTMLDivElement>(null), styleHost = useRef<HTMLDivElement>(null);
  // YOLO: the session lives in a ref; each source keeps its own (edited) boxes so switching back loses nothing
  const yolo = useRef<Awaited<ReturnType<typeof loadYolo>> | null>(null);
  const modelRef = useRef<HTMLInputElement>(null);
  const [modelName, setModelName] = useState("");
  const [source, setSource] = useState<Source>("rule");
  const stash = useRef<Partial<Record<Source, Sec[]>>>({});

  const parse = useCallback(async (name: string, bytes: Uint8Array) => {
    setStatus({ kind: "busy", msg: `Đang tách phần ${name}…` });
    try {
      const isDocx = /\.docx$/i.test(name) || (bytes[0] === 0x50 && bytes[1] === 0x4b);
      let sections: Section[], next: Doc;
      const isImg = IMG_RE.test(name);
      const r = isDocx ? await layoutDocx(bytes, measureHost.current!, styleHost.current!).catch(() => null) : null;
      if (r?.lines.length) { // DOCX laid out into pages, then the PDF pipeline (columns, bbox, box editing)
        sections = sectionsFromLines(r.lines, "pdf");
        next = { name, kind: "docx", pages: r.pages, lines: r.lines, pageEls: r.pageEls };
      } else if (isImg) { // photo / screenshot of a CV: page = the image, in pixels
        const bmp = await createImageBitmap(new Blob([bytes]));
        sections = [];
        next = { name, kind: "image", pages: [{ width: bmp.width, height: bmp.height, hasText: false }], img: URL.createObjectURL(new Blob([bytes])) };
        bmp.close();
      } else if (isDocx) { // fallback: paragraphs from the XML, no layout
        const lines = await readDocx(JSZip, bytes, xml => new DOMParser().parseFromString(xml, "application/xml"));
        sections = sectionsFromLines(lines, "docx");
        next = { name, kind: "docx", pages: [] };
      } else {
        const r = await readPdf(pdfjsLib, bytes.slice());
        sections = sectionsFromLines(r.lines, "pdf");
        next = { name, kind: "pdf", pages: r.pages, pdf: r.doc, lines: r.lines };
      }
      const ruleSecs = sections.map((s, id) => ({ ...s, id, orig: s.label, origBox: s.bbox, origText: s.text }));
      stash.current = { rule: ruleSecs }; setSource("rule");
      setDoc(prev => { prev?.pdf?.loadingTask?.destroy(); /* pdfjs 6: PDFDocumentProxy has no destroy() */ if (prev?.img) URL.revokeObjectURL(prev.img); return next; });
      setSecs(ruleSecs);
      setHidden(new Set()); setActive(null); setPage(0);
      if (isScan(next))
        setStatus({ kind: "warn", msg: `${isImg ? "File ảnh" : "PDF scan (không copy được chữ)"}: app sẽ dùng mô hình YOLO. ${yolo.current ? "" : "Mô hình đang nạp, chờ vài giây…"}` });
      else if (!sections.length) setStatus({ kind: "warn", msg: "Không tìm thấy chữ nào trong file." });
      else setStatus({ kind: "idle", msg: "" });
    } catch (e) {
      setStatus({ kind: "error", msg: `Không đọc được ${name}. Hãy thử một file PDF, DOCX hoặc ảnh khác. (${(e as Error).message})` });
    }
  }, []);

  useEffect(() => { parse(`${SAMPLES[0].name}.pdf`, b64ToBytes(SAMPLES[0].b64)); }, [parse]);
  // the bundled YOLO model loads in the background, so "Mô hình YOLO" works without opening a file;
  // a model opened by the user (button in the header) replaces it
  useEffect(() => {
    loadBuiltinYolo().then(s => { if (!yolo.current) { yolo.current = s; setModelName(BUILTIN_MODEL); } })
      .catch(e => console.warn("built-in YOLO model not loaded", e));
  }, []);

  const runYolo = async (d: Doc) => {
    if (!yolo.current || !d.pages.length) return;
    setStatus({ kind: "busy", msg: "YOLO đang gắn layout…" });
    try {
      const out: Sec[] = [];
      for (let p = 0; p < d.pages.length; p++) {
        setStatus({ kind: "busy", msg: `YOLO đang gắn layout trang ${p + 1}/${d.pages.length}…` });
        const img = await rasterPage(d, p, styleHost.current!), k = d.pages[p].width / img.width;
        for (const det of await detect(yolo.current, img)) {
          const bbox = det.box.map(v => v * k) as Box, text = textInBox(d.lines ?? [], p, bbox);
          out.push({ id: out.length, label: det.label, heading: "", page: p, bbox, text, orig: det.label, origBox: bbox, origText: text, score: det.score });
        }
      }
      out.sort((a, b) => a.page - b.page || a.bbox![1] - b.bbox![1] || a.bbox![0] - b.bbox![0]).forEach((s, i) => { s.id = i; });
      setSecs(out); setActive(null); setHidden(new Set()); setSource("yolo");
      setStatus(!out.length ? { kind: "warn", msg: "YOLO không tìm thấy box nào trên văn bản này (ngưỡng conf 0,25)." }
        : isScan(d) ? { kind: "warn", msg: "Bản scan/ảnh: đã gắn layout bằng YOLO. Chữ trong box chưa đọc được vì bản web chưa có OCR." }
        : { kind: "idle", msg: "" });
    } catch (e) {
      setStatus({ kind: "error", msg: `YOLO lỗi: ${(e as Error).message}` });
    }
  };
  // scans and images go to YOLO automatically; text documents stay on the rule parser (YOLO is one click away)
  useEffect(() => { if (doc && yolo.current && isScan(doc) && source === "rule") runYolo(doc); }, [doc, modelName]); // eslint-disable-line react-hooks/exhaustive-deps
  const switchTo = (to: Source) => {
    if (to === source || !doc) return;
    stash.current[source] = secs;
    const kept = stash.current[to];
    if (kept) { setSecs(kept); setSource(to); setActive(null); } else runYolo(doc);
  };
  const openModel = async (f: File | undefined) => {
    if (!f) return;
    setStatus({ kind: "busy", msg: `Đang nạp mô hình ${f.name}…` });
    try {
      yolo.current = await loadYolo(new Uint8Array(await f.arrayBuffer()));
      setModelName(f.name);
      if (doc) { stash.current[source] = secs; delete stash.current.yolo; }
      if (doc && (isScan(doc) || source === "yolo")) await runYolo(doc);
      else { setSource("rule"); if (doc) setSecs(stash.current.rule ?? secs); setStatus({ kind: "idle", msg: "" }); }
    } catch (e) {
      setStatus({ kind: "error", msg: `Không nạp được ${f.name}. Cần file .onnx xuất từ YOLO (yolo export format=onnx imgsz=1024). (${(e as Error).message})` });
    }
  };

  const openFile = async (f: File | undefined) => {
    if (!f) return;
    if (!/\.(pdf|docx)$/i.test(f.name) && !IMG_RE.test(f.name)) { setStatus({ kind: "error", msg: "Chỉ nhận file .pdf, .docx hoặc ảnh (.png, .jpg, .webp)." }); return; }
    parse(f.name, new Uint8Array(await f.arrayBuffer()));
  };

  const live = useMemo(() => secs.filter(s => !s.deleted), [secs]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const s of live) c[s.label] = (c[s.label] || 0) + 1;
    return c;
  }, [live]);
  const visible = live.filter(s => !hidden.has(s.label));
  const edited = secs.filter(s => s.label !== s.orig || moved(s) || s.deleted || (s.orig && s.text !== s.origText)).length;

  const toggle = (c: string) => setHidden(h => { const n = new Set(h); if (n.has(c)) n.delete(c); else n.add(c); return n; });
  const only = (c: string) => setHidden(new Set(CLASSES.filter(x => x !== c)));
  const relabel = (id: number, label: string) => setSecs(ss => ss.map(s => (s.id === id ? { ...s, label } : s)));
  const retext = (id: number, text: string) => setSecs(ss => ss.map(s => (s.id === id ? { ...s, text } : s)));
  const remove = (id: number) => { setSecs(ss => ss.map(s => (s.id === id ? { ...s, deleted: true } : s))); setActive(null); };
  const add = (pg: number, bbox: Box) => {
    const id = Math.max(-1, ...secs.map(s => s.id)) + 1, label = secs.find(s => s.id === active)?.label ?? "OTHER";
    setSecs(ss => [...ss, { id, label, heading: "", page: pg, bbox, text: textInBox(doc?.lines ?? [], pg, bbox), orig: "", origBox: null, origText: "" }]);
    setHidden(h => { const n = new Set(h); n.delete(label); return n; });
    setActive(id);
  };
  const resize = (id: number, bbox: Box) => setSecs(ss => ss.map(s => (s.id === id ? { ...s, bbox, text: textInBox(doc?.lines ?? [], s.page, bbox, s.heading) } : s)));

  const focus = (id: number) => {
    setActive(id);
    const s = secs.find(x => x.id === id);
    if (s && s.page !== page && !!doc?.pages.length) setPage(s.page);
    document.getElementById(`sec-${id}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };

  const resetAll = () => setSecs(ss => ss.filter(s => s.orig).map(s => ({ ...s, label: s.orig, bbox: s.origBox, text: s.origText, deleted: false })));
  const pages = doc?.pages.length ?? 0;

  return (
    <div
      className="min-h-full"
      onDragOver={e => { e.preventDefault(); setDragging(true); }}
      onDragLeave={e => { if (!e.relatedTarget) setDragging(false); }}
      onDrop={e => { e.preventDefault(); setDragging(false); setView("parse"); openFile(e.dataTransfer.files[0]); }}
    >
      <input ref={fileRef} id="file" type="file" accept=".pdf,.docx,.png,.jpg,.jpeg,.webp,.bmp" className="sr-only" onChange={e => { openFile(e.target.files?.[0]); e.target.value = ""; }} />
      <input ref={modelRef} type="file" accept=".onnx" className="sr-only" onChange={e => { openModel(e.target.files?.[0]); e.target.value = ""; }} />

      <header className="z-20 md:sticky md:top-0 border-b bg-card/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 md:px-6">
          <div className="mr-auto min-w-0">
            <h1 className="text-lg font-bold leading-tight tracking-tight">{view === "parse" ? "Tách CV theo từng phần" : VIEWS.find(v => v[0] === view)![1]}</h1>
            <p className="text-xs text-muted-foreground">{VIEWS.find(v => v[0] === view)![2]}</p>
          </div>
          <nav className="flex max-w-full items-center rounded-lg bg-muted p-1" aria-label="Chức năng">
            {VIEWS.map(([k, label]) => (
              <button key={k} type="button" aria-current={view === k ? "page" : undefined} onClick={() => setView(k)}
                className={`whitespace-nowrap rounded-md px-2 py-1 text-xs font-medium transition-colors sm:px-3 sm:text-sm ${view === k ? "bg-background text-foreground shadow" : "text-muted-foreground hover:text-foreground"}`}>
                {label}
              </button>
            ))}
          </nav>
          {view === "parse" && <>
          <select aria-label="Thử CV mẫu" defaultValue="" className="h-9 rounded-md border bg-card px-2 text-sm"
            onChange={e => { const s = SAMPLES.find(x => x.name === e.target.value); if (s) parse(`${s.name}.pdf`, b64ToBytes(s.b64)); e.target.value = ""; }}>
            <option value="" disabled>Thử CV mẫu…</option>
            {SAMPLES.map(s => <option key={s.name} value={s.name}>{s.name}{s.note ? ` · ${s.note}` : ""}</option>)}
          </select>
          <Button variant="outline" onClick={() => modelRef.current?.click()} title="Đã gắn sẵn yolo11s_coco (v5). Bấm để đổi sang file .onnx khác (yolo export model=best.pt format=onnx imgsz=1024)">
            <span className={`mr-2 h-2 w-2 rounded-full ${modelName ? "bg-emerald-500" : "bg-muted-foreground/40"}`} />
            {modelName ? `YOLO: ${modelName}` : "Đang nạp YOLO…"}
          </Button>
          <Button onClick={() => fileRef.current?.click()}>Tải CV lên</Button>
          </>}
        </div>
      </header>

      {view !== "parse" && (
        <main className="mx-auto grid max-w-[1400px] gap-3 px-4 py-4 md:px-6">
          {view === "jd" ? <JdRankView /> : <RagView />}
        </main>
      )}
      {/* hidden, not unmounted: keeps the open CV, its edits and the DOCX measuring hosts */}
      <main hidden={view !== "parse"} className="mx-auto max-w-[1400px] [&:not([hidden])]:grid gap-3 px-4 py-4 md:px-6">
        <ol className="grid gap-2 text-sm sm:grid-cols-3" aria-label="Các bước">
          {[
            ["Tải CV lên", "Bấm nút hoặc kéo thả PDF, DOCX, ảnh vào trang. App tự chọn cách xử lý."],
            ["Kiểm tra box", "Mỗi màu là một phần. Bấm box để chọn, kéo để chỉnh, kéo trên chỗ trống để vẽ thêm."],
            ["Sửa và lấy kết quả", "Đổi phần ở danh sách bên phải, rồi chép hoặc tải JSON."],
          ].map(([t, d], i) => (
            <li key={t} className="flex gap-3 rounded-lg border bg-card px-3 py-2.5">
              <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-primary text-xs font-semibold text-primary-foreground">{i + 1}</span>
              <span><span className="font-semibold">{t}</span><span className="block text-xs text-muted-foreground">{d}</span></span>
            </li>
          ))}
        </ol>

        {status.kind !== "idle" && (
          <div role="status" className={`flex items-center gap-2 rounded-md border px-3 py-2 text-sm ${status.kind === "error" ? "border-destructive text-destructive" : status.kind === "warn" ? "border-amber-500/60 bg-amber-50 text-amber-900 dark:bg-amber-950/40 dark:text-amber-200" : "bg-card text-muted-foreground"}`}>
            {status.kind === "busy" && <span className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-current border-t-transparent" aria-hidden />}
            <span className="min-w-0 flex-1">{status.msg}</span>
            {status.kind !== "busy" && <Button variant="ghost" size="sm" className="h-7 px-2" onClick={() => setStatus({ kind: "idle", msg: "" })} aria-label="Đóng thông báo">✕</Button>}
          </div>
        )}

        <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,460px)]">
          <section className="min-w-0 rounded-lg border bg-card" aria-label="Trang CV">
            <div className="flex flex-wrap items-center gap-2 border-b px-3 py-2">
              <div className="mr-auto min-w-0 truncate text-sm font-semibold" title={doc?.name}>{doc?.name ?? "Đang mở…"}</div>
              {pages > 0 && (
                <div className="flex items-center rounded-md border p-0.5" role="group" aria-label="Kết quả lấy từ">
                  {(["rule", "yolo"] as Source[]).map(k => (
                    <button key={k} type="button" aria-pressed={source === k} disabled={k === "yolo" && !modelName}
                      title={k === "yolo" && !modelName ? "Mô hình YOLO đang nạp" : undefined}
                      onClick={() => switchTo(k)}
                      className={`rounded px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${source === k ? "bg-primary text-primary-foreground" : "hover:bg-muted"}`}>
                      {k === "rule" ? "Tự động (luật)" : "Mô hình YOLO"}
                    </button>
                  ))}
                </div>
              )}
              {pages > 1 && (
                <div className="flex items-center gap-1" role="group" aria-label="Chọn trang">
                  <Button size="sm" variant="outline" className="h-7 px-2" disabled={page === 0} onClick={() => setPage(page - 1)} aria-label="Trang trước">‹</Button>
                  <span className="mono min-w-[3.5rem] text-center text-xs">{page + 1} / {pages}</span>
                  <Button size="sm" variant="outline" className="h-7 px-2" disabled={page === pages - 1} onClick={() => setPage(page + 1)} aria-label="Trang sau">›</Button>
                </div>
              )}
            </div>
            {pages > 0 && (
              <details className="border-b px-3 py-1.5 text-xs text-muted-foreground">
                <summary className="cursor-pointer select-none py-0.5 font-medium text-foreground">Cách chỉnh box</summary>
                <ul className="mt-1 grid gap-0.5 pb-1 sm:grid-cols-2">
                  <li>Bấm một box để chọn nó.</li>
                  <li>Kéo 8 ô vuông ở viền để đổi kích thước.</li>
                  <li>Kéo giữa box để di chuyển.</li>
                  <li>Kéo trên chỗ trống để vẽ box mới.</li>
                  <li>Phím mũi tên dịch box (giữ Shift để dịch xa hơn).</li>
                  <li>Alt + mũi tên đổi kích thước, Delete để xóa.</li>
                </ul>
              </details>
            )}
            <div className="p-3">
              {pages ? (
                <PageView doc={doc!} page={page} sections={visible.filter(s => s.page === page)} active={active} onPick={focus} onResize={resize} onAdd={add} onRemove={remove} />
              ) : doc?.kind === "docx" ? (
                <DocxFlow sections={visible} active={active} onPick={focus} />
              ) : (
                <div className="aspect-[1/1.414] w-full animate-pulse rounded bg-muted" />
              )}
            </div>
          </section>

          <section className="min-w-0 rounded-lg border bg-card lg:sticky lg:top-[76px]" aria-label="Kết quả">
            <Tabs defaultValue="sections">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2">
                <TabsList className="max-w-full justify-start overflow-x-auto">
                  <TabsTrigger value="sections">Các phần</TabsTrigger>
                  <TabsTrigger value="info">Thông tin chính</TabsTrigger>
                  <TabsTrigger value="json">JSON</TabsTrigger>
                  <TabsTrigger value="jd">So khớp JD</TabsTrigger>
                </TabsList>
                {edited > 0 && (
                  <Button variant="ghost" size="sm" onClick={resetAll} title="Đưa mọi box và nhãn về kết quả ban đầu">↺ Hoàn tác {edited} thay đổi</Button>
                )}
              </div>
              <div className="border-b px-3 py-2">
                <TagBar counts={counts} hidden={hidden} onToggle={toggle} onOnly={only} onAll={() => setHidden(new Set())} />
              </div>
              <TabsContent value="sections" className="m-0">
                <SectionList sections={visible} total={live.length} active={active} onPick={focus} onRelabel={relabel} onRetext={retext} onRemove={remove} isPdf={pages > 0} />
              </TabsContent>
              <TabsContent value="info" className="m-0"><KeyInfo sections={live} /></TabsContent>
              <TabsContent value="json" className="m-0"><JsonView sections={live} kind={doc?.kind ?? "pdf"} name={doc?.name ?? "cv"} /></TabsContent>
              <TabsContent value="jd" className="m-0"><MatchPanel sections={live} /></TabsContent>
            </Tabs>
          </section>
        </div>

        {/* DOCX is rendered here off-screen to measure its layout; styleHost keeps docx-preview's CSS for the page view */}
        <div ref={styleHost} hidden />
        <div ref={measureHost} aria-hidden className="pointer-events-none fixed left-[-99999px] top-0" />

        <footer className="text-xs leading-relaxed text-muted-foreground">
          Chế độ tự động tách theo cỡ chữ, chữ đậm, vị trí cột và tiêu đề song ngữ (bản web của <span className="mono">cvparse/pdf_layout.py</span>, đúng khoảng 80–84% số từ trên tập đã gán nhãn).
          Chế độ YOLO dùng mô hình .onnx bạn mở.
        </footer>
      </main>

      {dragging && (
        <div className="pointer-events-none fixed inset-0 z-50 grid place-items-center bg-background/80 p-6">
          <div className="rounded-xl border-2 border-dashed border-primary bg-card px-10 py-12 text-center">
            <div className="text-lg font-semibold">Thả file vào đây</div>
            <div className="text-sm text-muted-foreground">PDF, DOCX hoặc ảnh</div>
          </div>
        </div>
      )}
    </div>
  );
}

function TagBar({ counts, hidden, onToggle, onOnly, onAll }: {
  counts: Record<string, number>; hidden: Set<string>; onToggle: (c: string) => void; onOnly: (c: string) => void; onAll: () => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Lọc theo class">
      <span className="mr-1 text-xs text-muted-foreground">Hiện:</span>
      {CLASSES.filter(c => counts[c]).map(c => {
        const on = !hidden.has(c), n = counts[c];
        return (
          <button key={c} type="button" aria-pressed={on}
            title={`${c}. Bấm để ẩn/hiện, bấm đúp để chỉ xem ${VI[c]}.`}
            onClick={() => onToggle(c)} onDoubleClick={() => onOnly(c)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${on ? "bg-card" : "bg-muted text-muted-foreground line-through"}`}
            style={on ? { borderColor: COLORS[c] } : undefined}>
            <span className="h-2 w-2 rounded-full" style={{ background: COLORS[c] }} />
            {VI[c]}<span className="mono text-muted-foreground">{n}</span>
          </button>
        );
      })}
      {hidden.size > 0 && <Button variant="link" size="sm" className="h-7 px-1" onClick={onAll}>Hiện tất cả</Button>}
    </div>
  );
}

// Handle directions: [dx0, dy0, dx1, dy1] multipliers applied to the bbox edges while dragging.
const HANDLES: [string, number[], string][] = [
  ["nw", [1, 1, 0, 0], "nwse-resize"], ["n", [0, 1, 0, 0], "ns-resize"], ["ne", [0, 1, 1, 0], "nesw-resize"],
  ["e", [0, 0, 1, 0], "ew-resize"], ["se", [0, 0, 1, 1], "nwse-resize"], ["s", [0, 0, 0, 1], "ns-resize"],
  ["sw", [1, 0, 0, 1], "nesw-resize"], ["w", [1, 0, 0, 0], "ew-resize"], 
];
const HANDLE_POS: Record<string, string> = {
  nw: "left-0 top-0", n: "left-1/2 top-0", ne: "left-full top-0", e: "left-full top-1/2",
  se: "left-full top-full", s: "left-1/2 top-full", sw: "left-0 top-full", w: "left-0 top-1/2",
};

function PageView({ doc, page, sections, active, onPick, onResize, onAdd, onRemove }: {
  doc: Doc; page: number; sections: Sec[]; active: number | null; onPick: (id: number) => void; onResize: (id: number, b: Box) => void;
  onAdd: (page: number, b: Box) => void; onRemove: (id: number) => void;
}) {
  const [draft, setDraft] = useState<Box | null>(null);
  // drag on an empty part of the page draws a new box (in PDF points, like every other bbox)
  const draw = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as Element).closest("button") || e.button !== 0) return;
    const el = e.currentTarget, rect = el.getBoundingClientRect(), k = info.width / rect.width;
    const pt = (ev: { clientX: number; clientY: number }): [number, number] => [
      Math.min(Math.max(0, (ev.clientX - rect.left) * k), info.width), Math.min(Math.max(0, (ev.clientY - rect.top) * k), info.height)];
    const [x, y] = pt(e);
    let box: Box = [x, y, x, y];
    el.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => { const [x1, y1] = pt(ev); box = [Math.min(x, x1), Math.min(y, y1), Math.max(x, x1), Math.max(y, y1)]; setDraft(box); };
    const up = () => {
      el.removeEventListener("pointermove", move); el.removeEventListener("pointerup", up); el.removeEventListener("pointercancel", up);
      setDraft(null);
      if (box[2] - box[0] >= 6 && box[3] - box[1] >= 6) onAdd(page, box);
    };
    el.addEventListener("pointermove", move); el.addEventListener("pointerup", up); el.addEventListener("pointercancel", up);
  };
  const canvas = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const drag = (s: Sec, k: number[]) => (e: React.PointerEvent) => {
    e.preventDefault(); e.stopPropagation();
    const el = e.currentTarget as HTMLElement, rect = wrap.current!.getBoundingClientRect();
    const scale = info.width / rect.width, start = [e.clientX, e.clientY], b0 = s.bbox!;
    el.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const dx = (ev.clientX - start[0]) * scale, dy = (ev.clientY - start[1]) * scale;
      let [x0, y0, x1, y1] = [b0[0] + k[0] * dx, b0[1] + k[1] * dy, b0[2] + k[2] * dx, b0[3] + k[3] * dy];
      if (k.every(Boolean)) { // move: keep size, clamp inside the page
        const w = b0[2] - b0[0], h = b0[3] - b0[1];
        x0 = Math.min(Math.max(0, x0), info.width - w); y0 = Math.min(Math.max(0, y0), info.height - h); x1 = x0 + w; y1 = y0 + h;
      } else {
        [x0, x1] = [Math.max(0, Math.min(x0, x1 - 4)), Math.min(info.width, Math.max(x1, x0 + 4))];
        [y0, y1] = [Math.max(0, Math.min(y0, y1 - 4)), Math.min(info.height, Math.max(y1, y0 + 4))];
      }
      onResize(s.id, [x0, y0, x1, y1]);
    };
    const up = () => { el.removeEventListener("pointermove", move); el.removeEventListener("pointerup", up); el.removeEventListener("pointercancel", up); };
    el.addEventListener("pointermove", move); el.addEventListener("pointerup", up); el.addEventListener("pointercancel", up);
  };
  // Arrow keys nudge the active box by 1pt (Shift = 10pt); Alt+arrows grow/shrink its right/bottom edge.
  const nudge = (s: Sec) => (e: React.KeyboardEvent) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); onRemove(s.id); return; }
    if (!d || !s.bbox) return;
    e.preventDefault();
    const st = e.shiftKey ? 10 : 1, [x0, y0, x1, y1] = s.bbox, [dx, dy] = [d[0] * st, d[1] * st];
    onResize(s.id, e.altKey ? [x0, y0, Math.max(x0 + 4, x1 + dx), Math.max(y0 + 4, y1 + dy)] : [x0 + dx, y0 + dy, x1 + dx, y1 + dy]);
  };
  const info = doc.pages[page];
  const holder = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const src = doc.pageEls?.[page], h = holder.current;
    if (!src || !h) return;
    const el = src.cloneNode(true) as HTMLElement;
    Object.assign(el.style, { margin: "0", transformOrigin: "0 0", boxShadow: "none" });
    h.replaceChildren(el);
    const fit = () => { el.style.transform = `scale(${h.clientWidth / el.offsetWidth})`; };
    fit();
    const ro = new ResizeObserver(fit); ro.observe(h);
    return () => ro.disconnect();
  }, [doc, page]);
  useEffect(() => {
    if (!doc.pdf) return;
    let task: { cancel: () => void; promise: Promise<void> } | null = null, dead = false;
    (async () => {
      const p = await doc.pdf.getPage(page + 1);
      if (dead || !canvas.current) return;
      const vp = p.getViewport({ scale: Math.min(2.5, (1240 / info.width) * (window.devicePixelRatio > 1 ? 1 : 0.75)) });
      const c = canvas.current;
      c.width = vp.width; c.height = vp.height;
      task = p.render({ canvasContext: c.getContext("2d")!, viewport: vp });
      task!.promise.catch(() => {});
    })();
    return () => { dead = true; task?.cancel(); };
  }, [doc, page, info]);

  return (
    <div ref={wrap} onPointerDown={draw} className="relative mx-auto w-full max-w-[680px] cursor-crosshair touch-none select-none bg-white shadow-sm ring-1 ring-black/10" style={{ aspectRatio: `${info.width} / ${info.height}` }}>
      {draft && <div className="pointer-events-none absolute z-10 border-2 border-dashed border-primary bg-primary/10" style={{
        left: `${(draft[0] / info.width) * 100}%`, top: `${(draft[1] / info.height) * 100}%`,
        width: `${((draft[2] - draft[0]) / info.width) * 100}%`, height: `${((draft[3] - draft[1]) / info.height) * 100}%` }} />}
      {doc.pageEls ? <div ref={holder} className="absolute inset-0 overflow-hidden text-black" aria-label={`Trang ${page + 1}`} />
        : doc.img ? <img src={doc.img} alt={doc.name} draggable={false} className="block h-full w-full" />
        : <canvas ref={canvas} className="block h-full w-full" aria-label={`Trang ${page + 1}`} />}
      {sections.map(s => s.bbox && (
        <button key={s.id} type="button" onClick={() => onPick(s.id)} onKeyDown={active === s.id ? nudge(s) : undefined}
          onPointerDown={active === s.id ? drag(s, [1, 1, 1, 1]) : undefined}
          aria-label={`${s.label}: ${s.text.slice(0, 40)}. ${active === s.id ? "Kéo để di chuyển, phím mũi tên để dịch, Alt + mũi tên để đổi kích thước" : "Bấm để chọn"}`}
          className="absolute rounded-[2px] border-2 transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1"
          style={{
            left: `${(s.bbox[0] / info.width) * 100}%`, top: `${(s.bbox[1] / info.height) * 100}%`,
            width: `${((s.bbox[2] - s.bbox[0]) / info.width) * 100}%`, height: `${((s.bbox[3] - s.bbox[1]) / info.height) * 100}%`,
            borderColor: COLORS[s.label], background: `${COLORS[s.label]}${active === s.id ? "40" : "14"}`,
            borderStyle: s.label !== s.orig || moved(s) ? "dashed" : "solid",
            cursor: active === s.id ? "move" : "pointer", zIndex: active === s.id ? 2 : 1,
          }}>
          <span className="mono absolute -top-px left-[-2px] -translate-y-full whitespace-nowrap px-1 text-[9px] font-semibold leading-[1.5] text-white"
            style={{ background: COLORS[s.label] }}>{VI[s.label]}</span>
          {active === s.id && HANDLES.slice(0, 8).map(([name, k, cursor]) => (
            <span key={name} onPointerDown={drag(s, k)} aria-hidden
              className={`absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-[2px] border-2 bg-white ${HANDLE_POS[name]}`}
              style={{ borderColor: COLORS[s.label], cursor }} />
          ))}
        </button>
      ))}
    </div>
  );
}

function DocxFlow({ sections, active, onPick }: { sections: Sec[]; active: number | null; onPick: (id: number) => void }) {
  return (
    <div className="mx-auto grid max-w-[680px] gap-1 rounded bg-white p-6 text-neutral-900 shadow-sm ring-1 ring-black/10">
      <p className="mb-2 text-xs text-neutral-500">DOCX không có tọa độ trang, nên các phần được hiện theo thứ tự trong tài liệu.</p>
      {sections.map(s => (
        <button key={s.id} type="button" onClick={() => onPick(s.id)}
          className="rounded-sm border-l-4 py-1 pl-3 text-left text-[13px] leading-relaxed"
          style={{ borderColor: COLORS[s.label], background: active === s.id ? `${COLORS[s.label]}22` : undefined }}>
          {s.heading && <div className="font-semibold">{s.heading}</div>}
          <div className="whitespace-pre-wrap">{s.text}</div>
        </button>
      ))}
    </div>
  );
}

function SectionList({ sections, total, active, onPick, onRelabel, onRetext, onRemove, isPdf }: {
  sections: Sec[]; total: number; active: number | null; onPick: (id: number) => void; onRelabel: (id: number, l: string) => void;
  onRetext: (id: number, t: string) => void; onRemove: (id: number) => void; isPdf: boolean;
}) {
  return (
    <div className="grid max-h-[78vh] gap-2 overflow-y-auto p-3">
      <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
        {sections.length === total ? `${total} phần` : `${sections.length} / ${total} phần đang hiện`}
        <span className="ml-2 normal-case tracking-normal">Bấm vào chữ để sửa, chọn lại phần ở ô bên trái nếu gán sai.</span>
      </div>
      {sections.map(s => (
        <article key={s.id} id={`sec-${s.id}`} onClick={() => onPick(s.id)}
          className={`grid min-w-0 cursor-pointer gap-1.5 rounded-md border border-l-4 p-2.5 transition-colors ${active === s.id ? "bg-accent" : "hover:bg-muted/60"}`}
          style={{ borderLeftColor: COLORS[s.label] }}>
          <div className="flex flex-wrap items-center gap-2" onClick={e => e.stopPropagation()}>
            <Select value={s.label} onValueChange={v => onRelabel(s.id, v)}>
              <SelectTrigger className="h-7 w-[170px] text-xs font-semibold" aria-label="Phần này là">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {CLASSES.map(c => (
                  <SelectItem key={c} value={c} className="text-xs">
                    <span className="mr-2 inline-block h-2 w-2 rounded-full" style={{ background: COLORS[c] }} />{VI[c]}
                    <span className="mono ml-1.5 text-[10px] text-muted-foreground">{c}</span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {s.heading && <span className="min-w-0 truncate text-xs text-muted-foreground">{s.heading}</span>}
            {!s.orig && <Badge variant="secondary" className="text-[10px]">box mới</Badge>}
            {s.orig && moved(s) && <Badge variant="secondary" className="text-[10px]">box đã chỉnh</Badge>}
            {s.orig && !moved(s) && s.text !== s.origText && <Badge variant="secondary" className="text-[10px]">đã sửa chữ</Badge>}
            {s.orig && s.label !== s.orig && <Badge variant="secondary" className="text-[10px]">trước là {VI[s.orig]}</Badge>}
            {s.score !== undefined && <span className="mono text-[10px] text-muted-foreground" title="Độ tin cậy của YOLO">{Math.round(s.score * 100)}%</span>}
            {isPdf && <span className="mono ml-auto text-[11px] text-muted-foreground">tr.{s.page + 1}</span>}
            <Button variant="ghost" size="sm" className={`h-7 px-2 text-xs ${isPdf ? "" : "ml-auto"}`} onClick={() => onRemove(s.id)}>Xóa</Button>
          </div>
          {/* field-sizing grows the textarea with its content (Chrome/Edge 123+; others keep rows) */}
          <textarea value={s.text} onChange={e => onRetext(s.id, e.target.value)} onFocus={() => onPick(s.id)} onClick={e => e.stopPropagation()}
            rows={Math.min(12, s.text.split("\n").length + 1)} spellCheck={false} aria-label="Nội dung phần này, sửa được"
            placeholder="Box này chưa có chữ. Gõ nội dung vào đây."
            className="w-full resize-y rounded-md border border-transparent bg-transparent px-1.5 py-1 text-[13px] leading-relaxed [field-sizing:content] hover:border-border focus:border-ring focus:bg-card focus:outline-none" />
        </article>
      ))}
      {!sections.length && <p className="py-8 text-center text-sm text-muted-foreground">{total ? "Các phần đang bị ẩn. Bấm “Hiện tất cả” ở trên." : "Chưa có phần nào. Kéo trên trang để vẽ box."}</p>}
    </div>
  );
}

function KeyInfo({ sections }: { sections: Sec[] }) {
  const all = sections.map(s => s.text).join("\n");
  const fields = findFields(all);
  const pick = (k: string) => [...new Set(fields.filter(f => f[0] === k).map(f => f[3]))];
  const first = (l: string) => sections.find(s => s.label === l)?.text.replace(/\n/g, " ") ?? "";
  const rows: [string, string[]][] = [
    ["Họ tên", [first("NAME")].filter(Boolean)],
    ["Vị trí ứng tuyển", [first("JOB_TITLE")].filter(Boolean)],
    ["Email", pick("EMAIL")], ["Điện thoại", pick("PHONE")], ["Liên kết", pick("URL")],
    ["Mốc thời gian", pick("DATE").slice(0, 8)],
  ];
  return (
    <div className="grid gap-4 p-3">
      <dl className="grid gap-2.5">
        {rows.map(([k, v]) => (
          <div key={k} className="grid grid-cols-[120px_minmax(0,1fr)] gap-3 text-sm">
            <dt className="text-muted-foreground">{k}</dt>
            <dd className="min-w-0 break-words">{v.length ? v.join(" · ") : <span className="text-muted-foreground">không thấy</span>}</dd>
          </div>
        ))}
      </dl>
      <p className="text-xs leading-relaxed text-muted-foreground">
        Họ tên và vị trí lấy từ phần NAME và JOB_TITLE. Email, số điện thoại, liên kết và mốc thời gian lấy bằng regex (giống <span className="mono">regex_fields.py</span>),
        nên không cần nhãn NER cho các trường này.
      </p>
    </div>
  );
}

function JsonView({ sections, kind, name }: { sections: Sec[]; kind: string; name: string }) {
  const pre = useRef<HTMLPreElement>(null);
  const [copied, setCopied] = useState(false);
  const json = JSON.stringify(sections.map(s => ({
    section_label: s.label, heading_text: s.heading, text: s.text, source: kind, page: s.page,
    bbox: s.bbox && s.bbox.map(v => Math.round(v * 10) / 10),
  })), null, 2);
  const copy = async () => {
    try { await navigator.clipboard.writeText(json); setCopied(true); setTimeout(() => setCopied(false), 1500); }
    catch {
      const r = document.createRange(); r.selectNodeContents(pre.current!);
      const sel = window.getSelection(); sel?.removeAllRanges(); sel?.addRange(r);
    }
  };
  return (
    <div className="grid gap-2 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs text-muted-foreground">Cùng định dạng đầu ra với <span className="mono">pdf_layout.py</span>, đã gồm các nhãn bạn sửa.</span>
        <div className="flex gap-2">
          <Button size="sm" variant="outline" onClick={copy}>{copied ? "Đã chép" : "Chép"}</Button>
          <Button size="sm" asChild>
            <a href={`data:application/json;charset=utf-8,${encodeURIComponent(json)}`} download={name.replace(/\.\w+$/, "") + ".json"}>Tải JSON</a>
          </Button>
        </div>
      </div>
      <pre ref={pre} className="mono max-h-[70vh] overflow-auto rounded-md bg-muted p-3 text-[11.5px] leading-relaxed">{json}</pre>
    </div>
  );
}

const DEGREE = ["không rõ", "THPT", "Cao đẳng / trung cấp", "Đại học", "Thạc sĩ", "Tiến sĩ"];

function MatchPanel({ sections }: { sections: Sec[] }) {
  const samples = Object.keys(MATCH.jd_samples) as (keyof typeof MATCH.jd_samples)[];
  const [jd, setJdText] = useState<string>(MATCH.jd_samples[samples[0]]);
  const [wts, setWts] = useState<Weights>(defaultPercents);
  const [hrSkills, setHrSkills] = useState<{ important: string[]; required: string[] } | null>(null);
  const setJd = (t: string) => { setJdText(t); setHrSkills(null); };
  const r = useMemo(() => (jd.trim() && sections.length ? matchCV(sections, jd, { weights: wts, ...(hrSkills ?? {}) }) : null), [jd, sections, wts, hrSkills]);
  return (
    <div className="grid gap-3 p-3">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <span className="text-muted-foreground">JD mẫu:</span>
        {samples.map(k => (
          <Button key={k} size="sm" variant={jd === MATCH.jd_samples[k] ? "default" : "outline"} onClick={() => setJd(MATCH.jd_samples[k])}>
            {k.replace(/^jd_\d+_/, "").replace(/_/g, " ")}
          </Button>
        ))}
      </div>
      <textarea value={jd} onChange={e => setJd(e.target.value)} rows={8} aria-label="Mô tả công việc (JD)"
        placeholder="Dán mô tả công việc (JD) vào đây"
        className="w-full rounded-md border bg-background p-2 text-sm leading-relaxed" />
      {r && (
        <>
          <div className="flex items-baseline justify-between gap-2">
            <div className="min-w-0 truncate text-sm font-medium">{r.jd.title}{r.jd.position ? <span className="font-normal text-muted-foreground"> · {r.jd.position}</span> : null}</div>
            <div className="text-2xl font-semibold tabular-nums">{matchPct(r.score)}</div>
          </div>
          {r.missingRequired.length > 0 && (
            <div className="rounded-md border border-red-500 px-3 py-2 text-sm text-red-700 dark:text-red-300">Thiếu kỹ năng bắt buộc: {r.missingRequired.join(", ")} (điểm chung đã bị trừ)</div>
          )}
          <FactorBars parts={r.parts} weights={r.weights} semanticLabel="Nội dung (trùng từ)" />
          <details className="rounded-md border" open>
            <summary className="cursor-pointer px-3 py-2 text-sm font-medium">Trọng số từng yếu tố (HR tự điền)</summary>
            <div className="border-t p-3"><WeightEditor value={wts} onChange={setWts} /></div>
          </details>
          <details className="rounded-md border" open>
            <summary className="cursor-pointer px-3 py-2 text-sm font-medium">Kỹ năng của JD: chọn quan trọng / bắt buộc</summary>
            <div className="border-t p-3"><SkillPicker jd={r.jd} onChange={(important, required) => setHrSkills({ important, required })} /></div>
          </details>
          <dl className="grid gap-2 text-sm">
            <div className="grid grid-cols-[120px_minmax(0,1fr)] gap-3">
              <dt className="text-muted-foreground">Kỹ năng khớp</dt>
              <dd className="flex flex-wrap gap-1">{r.matched.length ? r.matched.map(s => <Badge key={s}>{s}</Badge>) : "—"}</dd>
            </div>
            <div className="grid grid-cols-[120px_minmax(0,1fr)] gap-3">
              <dt className="text-muted-foreground">Kỹ năng thiếu</dt>
              <dd className="flex flex-wrap gap-1">{r.missing.length ? r.missing.map(s => <Badge key={s} variant="outline">{s}</Badge>) : "—"}</dd>
            </div>
            <div className="grid grid-cols-[120px_minmax(0,1fr)] gap-3">
              <dt className="text-muted-foreground">Kinh nghiệm</dt>
              <dd>{r.cvYears} năm{r.jd.minYears ? ` / yêu cầu ${r.jd.minYears} năm` : ""}</dd>
            </div>
            <div className="grid grid-cols-[120px_minmax(0,1fr)] gap-3">
              <dt className="text-muted-foreground">Bằng cấp</dt>
              <dd>{DEGREE[r.cvDegree]}{r.jd.degreeLevel ? ` / yêu cầu ${DEGREE[r.jd.degreeLevel]}` : ""}</dd>
            </div>
            <div className="grid grid-cols-[120px_minmax(0,1fr)] gap-3">
              <dt className="text-muted-foreground">Vị trí</dt>
              <dd>{r.cvPosition || "chưa nhận ra"}{r.jd.position ? ` / JD: ${r.jd.position}` : ""}</dd>
            </div>
            {r.jd.languages.length > 0 && (
              <div className="grid grid-cols-[120px_minmax(0,1fr)] gap-3">
                <dt className="text-muted-foreground">Ngoại ngữ</dt>
                <dd>{r.languages.join(", ") || "không thấy"} / yêu cầu {r.jd.languages.join(", ")}</dd>
              </div>
            )}
          </dl>
          <p className="text-xs leading-relaxed text-muted-foreground">
            JD được xử lý trực tiếp từ văn bản, không qua YOLO. Điểm chung = tổng (trọng số × điểm yếu tố); trọng số mặc định lấy từ <span className="mono">match/match.yaml</span>.
            "Nội dung" ở bản web là độ trùng từ giữa JD và các phần JOB_TITLE, SUMMARY, EXPERIENCE, SKILLS, EDUCATION của CV; bản Python dùng embedding multilingual-E5.
          </p>
        </>
      )}
    </div>
  );
}
