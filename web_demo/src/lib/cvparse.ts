// Browser port of D:\Final\cvparse\pdf_layout.py (rule-based CV section parser).
// Same rules and thresholds (sections.ts is generated from sections.yaml); line extraction
// uses pdf.js instead of PyMuPDF, so results can differ slightly from the Python version.
import { SECTIONS } from "./sections";

export type Box = [number, number, number, number];
export interface Line { text: string; bbox: Box; size: number; bold: boolean; page: number; column: number }
export interface Section { label: string; heading: string; text: string; page: number; bbox: Box | null }

// 9 section classes since the 2026-10 relabel (certificates / languages -> EDUCATION, projects -> EXPERIENCE)
export const CLASSES = ["NAME", "JOB_TITLE", "CONTACT", "SUMMARY", "EDUCATION", "EXPERIENCE", "SKILLS", "ACHIEVEMENT", "OTHER"];
const HEADER = "HEADER";
const CONNECTORS = ["va", "and", "cua", "toi", "my"];

// ------------------------------------------------------------------ text helpers
export function fold(text: string): string {
  const s = text.replace(/đ/g, "d").replace(/Đ/g, "D").normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase();
  return s.replace(/[^a-z0-9]+/g, " ").trim().split(/\s+/).filter(Boolean).join(" ");
}
const words = (s: string) => s.split(/\s+/).filter(Boolean);
const isUpper = (s: string) => s !== s.toLowerCase() && s === s.toUpperCase();
const hasDigit = (s: string) => /\d/.test(s);
/** Python round(): banker's rounding, so styles and sort keys match the Python parser. */
function pyRound(x: number, nd = 0): number {
  const m = 10 ** nd, v = x * m, f = Math.floor(v), d = v - f;
  const r = d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
  return r / m;
}

const INVISIBLE = /[\u200b\u200c\u200d\u2060\ufeff\u00ad]/g;
const LIGATURES: Record<string, string> = { "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl" };
const BULLET_RE = /^\s*[•●▪■□◦○‣⁃∙·➢➤►▶✓✔❖◆◇★☆*]+\s*/u;
export function cleanLine(text: string): string {
  let s = text.normalize("NFC").replace(INVISIBLE, "").replace(/[\ufb00-\ufb04]/g, c => LIGATURES[c]);
  s = s.replace(/\s+/g, " ").trim().replace(BULLET_RE, "- ").replace(/^\s*[-–—]\s+/, "- ");
  return s.trim();
}

// ------------------------------------------------------------------ regex fields (regex_fields.py)
const PATTERNS: [string, RegExp][] = [
  ["EMAIL", /[\p{L}\p{N}_.+-]+@[\p{L}\p{N}_-]+(?:\.[\p{L}\p{N}_-]+)+/gu],
  ["URL", /(?:https?:\/\/|www\.)\S+|\b(?:linkedin\.com|github\.com|behance\.net)\/\S+/gu],
  ["PHONE", /(?<![\p{L}\p{N}_.])(?:\+?84|0)(?:[ .-]?\d){8,10}(?!\d)/gu],
  ["DATE", /(?:(?:tháng\s*)?\d{1,2}\s*(?:\/|năm)\s*)?(?:19|20)\d{2}(?:\s*[-–—~]\s*(?:(?:tháng\s*)?\d{1,2}\s*(?:\/|năm)\s*)?(?:(?:19|20)\d{2}|nay|hiện\s*(?:tại|nay)|present|now))?/giu],
];
export type Field = [string, number, number, string];
export function findFields(text: string): Field[] {
  const taken: [number, number][] = [], out: Field[] = [];
  for (const [label, rx] of PATTERNS) {
    for (const m of text.matchAll(rx)) {
      const s = m.index!, e = s + m[0].length;
      if (taken.some(([ts, te]) => s < te && ts < e)) continue;
      taken.push([s, e]);
      out.push([label, s, e, m[0].replace(/[.,;)]+$/, "")]);
    }
  }
  return out.sort((a, b) => a[1] - b[1]);
}

// ------------------------------------------------------------------ difflib.SequenceMatcher.ratio
function ratio(a: string, b: string): number {
  if (!a.length && !b.length) return 1;
  const match = (alo: number, ahi: number, blo: number, bhi: number): number => {
    // longest matching block, earliest in a, then earliest in b (difflib.find_longest_match)
    let bi = alo, bj = blo, bk = 0, len: Record<number, number> = {};
    for (let i = alo; i < ahi; i++) {
      const next: Record<number, number> = {};
      for (let j = blo; j < bhi; j++) {
        if (a[i] !== b[j]) continue;
        const k = (len[j - 1] || 0) + 1;
        next[j] = k;
        if (k > bk) { bi = i - k + 1; bj = j - k + 1; bk = k; }
      }
      len = next;
    }
    if (!bk) return 0;
    return bk + match(alo, bi, blo, bj) + match(bi + bk, ahi, bj + bk, bhi);
  };
  return (2 * match(0, a.length, 0, b.length)) / (a.length + b.length);
}

// ------------------------------------------------------------------ config
const cfg = SECTIONS;
const KEYWORDS: [string, string][] = Object.entries(cfg.labels as Record<string, string[]>)
  .flatMap(([label, kws]) => kws.map(k => [fold(k), label] as [string, string]));
const EXACT = new Set(KEYWORDS.map(([k]) => k));

// ------------------------------------------------------------------ layout
export function mergeSameRow(lines: Line[], maxGap = 6): Line[] {
  const out: Line[] = [];
  const sorted = [...lines].sort((p, q) => pyRound(p.bbox[1]) - pyRound(q.bbox[1]) || p.bbox[0] - q.bbox[0]);
  for (const ln of sorted) {
    const prev = out[out.length - 1];
    if (prev && Math.abs(prev.bbox[1] - ln.bbox[1]) < 2 && Math.abs(prev.bbox[3] - ln.bbox[3]) < 2
        && ln.bbox[0] - prev.bbox[2] >= 0 && ln.bbox[0] - prev.bbox[2] < maxGap) {
      out[out.length - 1] = { text: `${prev.text} ${ln.text}`,
        bbox: [prev.bbox[0], Math.min(prev.bbox[1], ln.bbox[1]), ln.bbox[2], Math.max(prev.bbox[3], ln.bbox[3])],
        size: Math.max(prev.size, ln.size), bold: prev.bold && ln.bold, page: ln.page, column: 0 };
    } else out.push(ln);
  }
  return out;
}

function columnSplit(lines: Line[], width: number, minGap: number): number | null {
  const lo = Math.trunc(width * minGap), hi = Math.trunc(width * (1 - minGap));
  let bestX: number | null = null, bestCross = lines.length;
  for (let x = lo; x < hi; x++) {
    const cross = lines.filter(l => l.bbox[0] < x && x < l.bbox[2]).length;
    if (cross < bestCross) { bestX = x; bestCross = cross; }
  }
  if (bestX === null) return null;
  const left = lines.filter(l => l.bbox[2] <= bestX!).length, right = lines.filter(l => l.bbox[0] >= bestX!).length;
  return Math.min(left, right) >= 3 && bestCross <= 0.15 * lines.length ? bestX : null;
}

export function readingOrder(lines: Line[], width: number, minGap: number): Line[] {
  const split = columnSplit(lines, width, minGap);
  const sorted = [...lines].sort((p, q) => p.bbox[1] - q.bbox[1] || p.bbox[0] - q.bbox[0]);
  if (split === null) return sorted;
  let out: Line[] = [], left: Line[] = [], right: Line[] = [];
  for (const ln of sorted) {
    if (ln.bbox[0] < split && split < ln.bbox[2]) { out = out.concat(left, right, [ln]); left = []; right = []; }
    else if (ln.bbox[2] <= split) { ln.column = 1; left.push(ln); }
    else { ln.column = 2; right.push(ln); }
  }
  return out.concat(left, right);
}

// ------------------------------------------------------------------ headings
const letterSpaced = (text: string) => { const t = words(text); return t.length > 2 && t.filter(w => w.length <= 2).length > t.length / 2; };
// pdf.js spaces out tracked letters ("N H À  P H Á T") where PyMuPDF keeps words; estimate the real word count
const nWords = (text: string) => (letterSpaced(text) ? Math.ceil(text.replace(/\s/g, "").length / 5) : words(text).length);

export function matchLabel(text: string): string | null {
  const t = fold(text);
  if (!t) return null;
  if (letterSpaced(t)) {
    const compact = t.replace(/ /g, "");
    for (const [k, label] of KEYWORDS) if (k.replace(/ /g, "") === compact) return label;
  }
  const padded = ` ${t} `;
  const hits = KEYWORDS.filter(([k]) => padded.includes(` ${k} `))
    .map(([k, label]) => ({ pos: padded.indexOf(` ${k} `), k, label }))
    .sort((p, q) => p.pos - q.pos || q.k.length - p.k.length || (p.k < q.k ? -1 : p.k > q.k ? 1 : 0)
      || (p.label < q.label ? -1 : 1));
  if (hits.length) {
    const covered = new Set([...hits.flatMap(h => h.k.split(" ")), ...CONNECTORS]);
    const best = hits[0];
    const starts = best.pos === 0 && words(t).length <= words(best.k).length + 2;
    return starts || words(t).every(w => covered.has(w)) ? best.label : null;
  }
  let best = KEYWORDS[0], bestR = -1;
  for (const kw of KEYWORDS) { const r = ratio(t, kw[0]); if (r > bestR) { best = kw; bestR = r; } }
  return bestR >= cfg.heading.fuzzy_ratio ? best[1] : null;
}

function looksLikeHeading(ln: Line, body: number): boolean {
  const h = cfg.heading, w = words(ln.text);
  const n = letterSpaced(ln.text) ? 1 + ln.text.split("  ").length - 1 : w.length;
  if (!w.length || n > h.max_words || /[.,;]$/.test(ln.text.trimEnd())) return false;
  return /\p{L}/u.test(ln.text) && (ln.size > body + h.size_margin || ln.bold || isUpper(ln.text));
}
const style = (ln: Line) => `${pyRound(ln.size)}|${ln.bold}|${isUpper(ln.text)}`;

function mostCommon<T>(items: T[]): [T, number] | null {
  const c = new Map<T, number>();
  for (const it of items) c.set(it, (c.get(it) || 0) + 1);
  let best: [T, number] | null = null;
  for (const e of c) if (!best || e[1] > best[1]) best = e;
  return best;
}

export function findHeadings(lines: Line[]): Map<number, string> {
  const sizes = new Map<number, number>();
  for (const ln of lines) { const s = pyRound(ln.size, 1); sizes.set(s, (sizes.get(s) || 0) + ln.text.length); }
  let body = 0, bestN = -1;
  for (const [s, n] of sizes) if (n > bestN) { body = s; bestN = n; }
  const cands = lines.map((ln, i) => (looksLikeHeading(ln, body) ? i : -1)).filter(i => i >= 0);
  const found = new Map<number, string>();
  for (const i of cands) { const lab = matchLabel(lines[i].text); if (lab) found.set(i, lab); }
  const styleCount = new Map<string, number>();
  for (const i of found.keys()) styleCount.set(style(lines[i]), (styleCount.get(style(lines[i])) || 0) + 1);
  const shared = Math.max(0, ...styleCount.values()) >= 2;
  const kept = new Map<number, string>();
  for (const [i, lab] of found)
    if (!shared || styleCount.get(style(lines[i]))! >= 2 || EXACT.has(fold(lines[i].text))) kept.set(i, lab);
  if (shared) {
    const headStyle = mostCommon([...found.keys()].map(i => style(lines[i])))![0];
    for (const i of cands) {
      if (kept.has(i) || style(lines[i]) !== headStyle) continue;
      const t = `${fold(lines[i].text)} `;
      for (const [k, lab] of KEYWORDS) if (t.startsWith(`${k} `)) kept.set(i, lab);
    }
  }
  const repeats = new Map<string, number>();
  for (const i of kept.keys()) { const f = fold(lines[i].text); repeats.set(f, (repeats.get(f) || 0) + 1); }
  const out = new Map<number, string>();
  for (const [i, lab] of [...kept].sort((p, q) => p[0] - q[0])) if (repeats.get(fold(lines[i].text)) === 1) out.set(i, lab);
  return out;
}

// ------------------------------------------------------------------ header split
function nameKey(lines: Line[], headings: Map<number, string>): string {
  const cands = lines.filter((ln, i) => !headings.has(i) && ln.page === lines[0].page && nWords(ln.text) <= 6
    && !hasDigit(ln.text) && !findFields(ln.text).length);
  if (!cands.length) return "";
  return fold(cands.reduce((m, ln) => (ln.size > m.size ? ln : m)).text);
}

function headerLabel(ln: Line, prev: string, prevLn: Line | null, name: string): string {
  const h = cfg.header, t = fold(ln.text);
  if (t && t === name) return "NAME";
  if (findFields(ln.text).some(f => f[0] !== "DATE") || ln.text.includes("@")
      || h.contact_keywords.some((k: string) => t.startsWith(k))) return "CONTACT";
  if ((prev === "NAME" || prev === "JOB_TITLE") && prevLn
      && pyRound(ln.size) === pyRound(prevLn.size) && ln.bold === prevLn.bold) return prev;
  const n = nWords(ln.text);
  if (prev === "NAME" && n <= h.job_title_max_words) return "JOB_TITLE";
  if (prev === "SUMMARY" || (n >= h.summary_min_words && !hasDigit(ln.text))) return "SUMMARY";
  return "CONTACT";
}

function isContactOnly(text: string): boolean {
  const f = findFields(text).filter(x => x[0] !== "DATE");
  return f.length > 0 && f.reduce((s, x) => s + x[3].length, 0) >= 0.8 * text.replace(/ /g, "").length;
}

function sideHeadings(lines: Line[], headings: Map<number, string>): [Line[], Map<number, string>] {
  const out: Line[] = [], newHeads = new Map<number, string>();
  const pages = [...new Set(lines.map(l => l.page))].sort((a, b) => a - b);
  for (const page of pages) {
    let idx = lines.map((l, i) => (l.page === page ? i : -1)).filter(i => i >= 0);
    const left = idx.filter(i => lines[i].column === 1);
    const nHead = left.filter(i => headings.has(i)).length;
    if (nHead >= 2 && nHead >= 0.4 * left.length) {
      const key = (i: number) => lines[i].bbox[1] - (lines[i].column === 1 ? 6 : 0);
      idx = [...idx].sort((p, q) => key(p) - key(q) || lines[p].bbox[0] - lines[q].bbox[0]);
      for (const i of idx) lines[i].column = 0;
    }
    for (const i of idx) { if (headings.has(i)) newHeads.set(out.length, headings.get(i)!); out.push(lines[i]); }
  }
  return [out, newHeads];
}

// ------------------------------------------------------------------ sections
export function sectionsFromLines(input: Line[], source: "pdf" | "docx"): Section[] {
  if (!input.length) return [];
  let lines = input, headings = findHeadings(lines);
  if (source === "pdf") [lines, headings] = sideHeadings(lines, headings);
  const name = nameKey(lines, headings);
  const top = new Map<number, number>();
  for (const i of headings.keys()) top.set(lines[i].page, Math.min(top.get(lines[i].page) ?? Infinity, lines[i].bbox[1]));

  const tagged: [string, string, Line][] = [];
  let label = HEADER, heading = "", prev = "", prevLn: Line | null = null;
  lines.forEach((ln, i) => {
    if (ln.column === 2 && (i === 0 || lines[i - 1].column !== 2) && !headings.has(i)
        && ln.bbox[1] < (top.get(ln.page) ?? Infinity)) { label = HEADER; heading = ""; prev = ""; }
    if (headings.has(i)) { label = headings.get(i)!; heading = ln.text; return; }
    // the name opens the header block wherever it sits (e.g. right column next to LANGUAGE)
    if (name && fold(ln.text) === name) { label = HEADER; heading = ""; prev = ""; }
    let lab = label === HEADER ? headerLabel(ln, prev, prevLn, name) : label;
    if (lab !== "CONTACT" && lab !== "REFERENCE" && isContactOnly(ln.text)) lab = "CONTACT";
    prev = lab; prevLn = ln;
    tagged.push([lab, label !== HEADER ? heading : "", ln]);
  });

  const groups: { label: string; heading: string; page: number; lines: Line[] }[] = [];
  for (const [lab, head, ln] of tagged) {
    const last = groups[groups.length - 1];
    if (last && last.label === lab && last.heading === head && last.page === ln.page) last.lines.push(ln);
    else groups.push({ label: lab, heading: head, page: ln.page, lines: [ln] });
  }
  return groups.map(g => ({
    label: g.label, heading: g.heading, page: g.page, text: g.lines.map(l => l.text).join("\n"),
    bbox: source === "pdf" ? [Math.min(...g.lines.map(l => l.bbox[0])), Math.min(...g.lines.map(l => l.bbox[1])),
      Math.max(...g.lines.map(l => l.bbox[2])), Math.max(...g.lines.map(l => l.bbox[3]))] : null,
  }));
}

/** Text of the lines on `page` whose centre lies inside `box`, kept in reading order (used after a user edits a box). */
export function textInBox(lines: Line[], page: number, box: Box, skip = ""): string {
  return lines.filter(l => {
    const cx = (l.bbox[0] + l.bbox[2]) / 2, cy = (l.bbox[1] + l.bbox[3]) / 2;
    return l.page === page && l.text !== skip && box[0] <= cx && cx <= box[2] && box[1] <= cy && cy <= box[3];
  }).map(l => l.text).join("\n");
}

// ------------------------------------------------------------------ PDF (pdf.js)
export interface PdfPageInfo { width: number; height: number; hasText: boolean }

/** `lib` is the pdfjs-dist module; passing it in keeps this file usable from Node for tests. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function readPdf(lib: any, data: Uint8Array): Promise<{ lines: Line[]; pages: PdfPageInfo[]; doc: any }> {
  const doc = await lib.getDocument({ data, disableFontFace: true, isEvalSupported: false }).promise;
  const lines: Line[] = [], pages: PdfPageInfo[] = [];
  for (let p = 1; p <= doc.numPages; p++) {
    const page = await doc.getPage(p);
    const vp = page.getViewport({ scale: 1 });
    await page.getOperatorList(); // loads font objects so their names (…-Bold) are available
    const tc = await page.getTextContent();
    const chars = tc.items.map((it: { str?: string }) => it.str || "").join("").replace(/\s+/g, "");
    const bad = [...chars].filter(c => c === "\ufffd" || c.charCodeAt(0) < 32).length;
    const hasText = chars.length >= 30 && bad / chars.length < 0.1;
    pages.push({ width: vp.width, height: vp.height, hasText });
    if (!hasText) continue;

    const fontBold = (fn: string) => {
      try { const f = page.commonObjs.get(fn); return !!(f && (f.bold || f.black || /bold|black|heavy/i.test(f.name || ""))); }
      catch { return /bold/i.test(tc.styles[fn]?.fontFamily || ""); }
    };
    // pdf.js items are spans; glue spans on the same baseline into lines (PyMuPDF "lines")
    const raw: Line[] = [];
    let cur: (Line & { base: number }) | null = null;
    for (const it of tc.items as { str: string; transform: number[]; width: number; fontName: string; hasEOL: boolean }[]) {
      if (!("str" in it)) continue;
      const tx = lib.Util.transform(vp.transform, it.transform);
      const size = Math.hypot(tx[2], tx[3]);
      if (!it.str.trim()) {
        if (cur && it.str && Math.abs(cur.base - tx[5]) < 1 && it.width < size) { cur.text += " "; cur.bbox[2] = Math.max(cur.bbox[2], tx[4] + it.width); }
        if (it.hasEOL) cur = null;
        continue;
      }
      const st = tc.styles[it.fontName] || {};
      const asc = st.ascent > 0 ? st.ascent : 0.8, desc = st.descent <= 0 ? st.descent : -0.2; // NaN for some Type3 fonts
      const x0 = tx[4], base = tx[5], x1 = x0 + it.width;
      const box: Box = [x0, base - asc * size, x1, base - desc * size];
      const bold = fontBold(it.fontName);
      const gap = cur ? x0 - cur.bbox[2] : 0;
      if (cur && Math.abs(cur.base - base) < 1 && gap > -size * 0.3 && gap < size * 0.6) {
        cur.text += it.str; // pdf.js emits its own space items for word gaps; tracked letters stay glued
        cur.bbox = [Math.min(cur.bbox[0], x0), Math.min(cur.bbox[1], box[1]), Math.max(cur.bbox[2], x1), Math.max(cur.bbox[3], box[3])];
        cur.size = Math.max(cur.size, size); cur.bold = cur.bold && bold;
      } else {
        cur = { text: it.str, bbox: box, size, bold, page: p - 1, column: 0, base };
        raw.push(cur);
      }
      if (it.hasEOL) cur = null;
    }
    const seen = new Set<string>(), uniq: Line[] = [];
    for (const r of raw) {
      const text = cleanLine(r.text);
      const key = `${text}|${pyRound(r.bbox[0] / 3)}|${pyRound(r.bbox[1] / 3)}`;
      if (!text || seen.has(key)) continue; // Canva draws shadows / fake bold twice
      seen.add(key);
      uniq.push({ text, bbox: r.bbox, size: r.size, bold: r.bold, page: r.page, column: 0 });
    }
    lines.push(...readingOrder(mergeSameRow(uniq), vp.width, cfg.heading.column_min_gap));
  }
  return { lines, pages, doc };
}

/** Word boxes in reading order (DOM order for a rendered DOCX) -> lines, same cleanup as readPdf. */
export function linesFromWords(items: { text: string; box: Box; size: number; bold: boolean }[], page: number, width: number): Line[] {
  const raw: Line[] = [];
  let cur: Line | null = null;
  for (const it of items) {
    const gap = cur ? it.box[0] - cur.bbox[2] : 0;
    if (cur && Math.abs(cur.bbox[3] - it.box[3]) < it.size * 0.3 && gap > -it.size * 0.3 && gap < it.size * 0.6) {
      cur.text += gap > it.size * 0.15 ? ` ${it.text}` : it.text; // runs split mid-word sit flush
      cur.bbox = [Math.min(cur.bbox[0], it.box[0]), Math.min(cur.bbox[1], it.box[1]), Math.max(cur.bbox[2], it.box[2]), Math.max(cur.bbox[3], it.box[3])];
      cur.size = Math.max(cur.size, it.size); cur.bold = cur.bold && it.bold;
    } else raw.push(cur = { text: it.text, bbox: [...it.box], size: it.size, bold: it.bold, page, column: 0 });
  }
  const uniq = raw.map(r => ({ ...r, text: cleanLine(r.text) })).filter(r => r.text);
  return readingOrder(mergeSameRow(uniq), width, cfg.heading.column_min_gap);
}

// ------------------------------------------------------------------ DOCX (JSZip + DOMParser)
const W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const MC = "http://schemas.openxmlformats.org/markup-compatibility/2006";
const on = (el: Element | null | undefined) => !!el && !["0", "false", "off"].includes(el.getAttributeNS(W, "val") ?? "1");
const child = (el: Element, ...path: string[]): Element | null => {
  let cur: Element | null = el;
  for (const name of path) cur = cur ? [...cur.children].find(c => c.namespaceURI === W && c.localName === name) ?? null : null;
  return cur;
};

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function readDocx(JSZip: any, data: Uint8Array, parse: (xml: string) => Document): Promise<Line[]> {
  const z = await JSZip.loadAsync(data);
  const styles = new Map<string, [number, boolean, boolean]>();
  if (z.file("word/styles.xml")) {
    const raw = new Map<string, [number | null, boolean | null, boolean, string | null]>();
    for (const st of [...parse(await z.file("word/styles.xml").async("string")).getElementsByTagNameNS(W, "style")]) {
      const sid = st.getAttributeNS(W, "styleId") || "";
      const sz = child(st, "rPr", "sz"), b = child(st, "rPr", "b"), based = child(st, "basedOn");
      const name = (child(st, "name")?.getAttributeNS(W, "val") || sid).toLowerCase();
      raw.set(sid, [sz ? Number(sz.getAttributeNS(W, "val")) / 2 : null, b ? on(b) : null,
        name.startsWith("heading") || name.startsWith("title"), based?.getAttributeNS(W, "val") || null]);
    }
    const resolve = (sid: string, depth = 0): [number, boolean, boolean] => {
      let [size, bold, head, base] = raw.get(sid) ?? [null, null, false, null];
      if (base && depth < 10 && (size === null || bold === null)) {
        const [bs, bb, bh] = resolve(base, depth + 1);
        size = size || bs; bold = bold ?? bb; head = head || bh;
      }
      return [size || 0, !!bold, head];
    };
    for (const sid of raw.keys()) styles.set(sid, resolve(sid));
  }
  const parts = Object.keys(z.files).filter(n => /^word\/header\d*\.xml$/.test(n)).sort();
  const lines: Line[] = [];
  for (const part of [...parts, "word/document.xml"]) {
    if (!z.file(part)) continue;
    const root = parse(await z.file(part).async("string"));
    const skip = new Set<Element>();
    for (const fb of [...root.getElementsByTagNameNS(MC, "Fallback")])
      for (const p of [...fb.getElementsByTagNameNS(W, "p")]) skip.add(p);
    for (const p of [...root.getElementsByTagNameNS(W, "p")]) {
      if (skip.has(p) || p.getElementsByTagNameNS(W, "txbxContent").length) continue;
      const ps = child(p, "pPr", "pStyle");
      const [psize, pbold, head] = styles.get(ps?.getAttributeNS(W, "val") || "Normal") ?? [0, false, false];
      const txt: string[] = [], sizes: number[] = [], bolds: boolean[] = [];
      for (const r of [...p.getElementsByTagNameNS(W, "r")]) {
        let t = [...r.getElementsByTagNameNS(W, "*")].filter(x => x.localName === "t" || x.localName === "tab")
          .map(x => (x.localName === "t" ? x.textContent || "" : "")).join("");
        if (r.getElementsByTagNameNS(W, "tab").length && !t) t = " ";
        if (!t.trim()) { txt.push(t); continue; }
        const sz = child(r, "rPr", "sz"), b = child(r, "rPr", "b");
        sizes.push(sz ? Number(sz.getAttributeNS(W, "val")) / 2 : psize);
        bolds.push(b ? on(b) : pbold);
        txt.push(t);
      }
      const text = cleanLine(txt.join(""));
      if (text) lines.push({ text, bbox: [0, 0, 0, 0], size: (sizes.length ? Math.max(...sizes) : psize) + (head ? 2 : 0),
        bold: head || (bolds.length > 0 && bolds.every(Boolean)), page: 0, column: 0 });
    }
  }
  return lines;
}
