// Question answering over the CV collection in the browser: TypeScript port of rag/rag.py.
// Chunks (CV sections, long ones split) come prebuilt from outputs/rag/chunks.jsonl via collectionData.ts.
// Retrieval = BM25 (k1 1.5, b 0.75) with the cv / section filters guessed from the question.
// ponytail: no dense E5 here (needs a ~120 MB model in the page); rag.evaluate reports MRR 0.78 for
// bm25+filters vs 0.82 for hybrid+filters on the same 424 questions.
// Answer: extractive (chunks + sources), or written by a local Ollama model when one answers on localhost:11434.
import { COLLECTION } from "./collectionData";
import { MATCH } from "./matchData";
import { positionFor } from "./match";

export const SECTION_VI: Record<string, string> = {
  NAME: "Họ tên", JOB_TITLE: "Vị trí", CONTACT: "Liên hệ", SUMMARY: "Giới thiệu", EDUCATION: "Học vấn",
  EXPERIENCE: "Kinh nghiệm làm việc", SKILLS: "Kỹ năng", CERTIFICATION: "Chứng chỉ", PROJECT: "Dự án",
  ACHIEVEMENT: "Thành tích", LANGUAGE: "Ngoại ngữ", REFERENCE: "Tham chiếu", OTHER: "Khác",
};
// question words -> section filter (same as rag.rag.SECTION_HINTS)
const SECTION_HINTS: [string, string[]][] = [
  ["EDUCATION", ["học trường", "trường nào", "tốt nghiệp", "học vấn", "bằng cấp", "chuyên ngành", "gpa", "education"]],
  ["EXPERIENCE", ["làm ở", "công ty", "kinh nghiệm làm việc", "từng làm", "đã làm", "experience"]],
  ["CERTIFICATION", ["chứng chỉ", "certificate", "ielts", "toeic"]],
  ["CONTACT", ["email", "số điện thoại", "liên hệ", "địa chỉ", "sđt"]],
];

export interface Chunk { id: number; cv: string; section: string; name: string; text: string; passage: string }
export interface Hit { chunk: Chunk; score: number }
export interface Filters { cv?: string; section?: string; position?: string }
export interface Answer { question: string; mode: string; filters: Filters; answer: string; hits: Hit[] }

const norm = (s: string) => s.normalize("NFC").toLowerCase().split(/\s+/).filter(Boolean).join(" ");
const tokens = (s: string) => norm(s).match(/[\p{L}\p{M}\p{N}_]+/gu) ?? [];   // Python \w+
// syllables + syllable bigrams, same as rag.rag.terms in Python
const terms = (s: string) => { const t = tokens(s); return t.concat(t.slice(1).map((b, i) => `${t[i]}_${b}`)); };

export const CHUNKS: Chunk[] = COLLECTION.chunks.map(([cv, section, name, text], id) => ({
  id, cv, section, name, text,
  passage: `Ứng viên ${name} (${cv}) - ${SECTION_VI[section] ?? section}:\n${text}`,
}));

class BM25 {
  private tfs: Map<string, number>[];
  private lens: number[];
  private avg: number;
  private idf = new Map<string, number>();
  private k1: number;
  private b: number;
  constructor(docs: string[], k1 = 1.5, b = 0.75) {
    this.k1 = k1; this.b = b;
    this.tfs = docs.map(d => { const m = new Map<string, number>(); for (const t of terms(d)) m.set(t, (m.get(t) ?? 0) + 1); return m; });
    this.lens = this.tfs.map(tf => [...tf.values()].reduce((a, v) => a + v, 0));
    this.avg = this.lens.reduce((a, v) => a + v, 0) / Math.max(docs.length, 1);
    const df = new Map<string, number>();
    for (const tf of this.tfs) for (const t of tf.keys()) df.set(t, (df.get(t) ?? 0) + 1);
    for (const [t, n] of df) this.idf.set(t, Math.log(1 + (docs.length - n + 0.5) / (n + 0.5)));
  }
  scores(query: string): number[] {
    const q = [...new Set(terms(query))];
    return this.tfs.map((tf, i) => {
      const base = this.k1 * (1 - this.b + this.b * this.lens[i] / Math.max(this.avg, 1e-9));
      let s = 0;
      for (const t of q) { const f = tf.get(t); if (f) s += this.idf.get(t)! * f * (this.k1 + 1) / (f + base); }
      return s;
    });
  }
}
// ---- skill knowledge base (rag.rag.skill_kb / expand_question): taxonomy positions from matchData.ts
const KB_HINTS = ["cần kỹ năng", "kỹ năng gì", "kỹ năng nào", "yêu cầu gì", "cần những gì", "cần biết gì", "what skills"];
const FIT_HINTS = ["phù hợp", "cho vị trí", "ứng tuyển vị trí", "làm vị trí", "tìm ứng viên", "suitable for"];
function positionNamed(text: string) {
  const t = norm(text);
  const named = MATCH.positions.filter(p => t.includes(norm(p.name))).sort((a, b) => b.name.length - a.name.length);
  return named[0] ?? positionFor(text);
}
/** "Vị trí X cần kỹ năng gì?" answered from the taxonomy; null when the question is not of that kind. */
export function skillKb(question: string): Answer | null {
  const q = norm(question);
  if (!KB_HINTS.some(h => q.includes(h)) || /(?<![\p{L}\p{N}_])cv[_ ]?\d+/u.test(q)) return null;
  const pos = positionNamed(question);
  if (!pos) return null;
  const groups = new Map<string, string[]>();
  const group = MATCH.skill_group as Record<string, readonly string[]>;
  for (const s of pos.skills) { const g = group[s]?.[1] ?? "Khác"; (groups.get(g) ?? groups.set(g, []).get(g)!).push(s); }
  const text = [...groups].map(([g, ss]) => `- ${g}: ${ss.join(", ")}`).join("\n");
  return { question, mode: "skill_kb", filters: { position: pos.name }, hits: [],
    answer: `Vị trí ${pos.name} (ngành ${(MATCH.industries as Record<string, string>)[pos.industry]}) thường cần:\n${text}` };
}
export function expandQuestion(question: string): [string, string | null] {
  const q = norm(question);
  if (!FIT_HINTS.some(h => q.includes(h))) return [question, null];
  const pos = positionNamed(question);
  return pos ? [`${question} ${pos.skills.join(", ")}`, pos.name] : [question, null];
}

let bm25: BM25 | null = null;   // built on first question (~2 100 chunks, a few ms)

export function guessFilters(question: string): Filters {
  const q = norm(question), f: Filters = {};
  const m = q.match(/(?<![\p{L}\p{N}_])cv[_ ]?(\d+)(?![\p{L}\p{N}_])/u);
  if (m) f.cv = `CV_${m[1]}`;
  for (const [sec, hints] of SECTION_HINTS) if (hints.some(h => q.includes(h))) { f.section = sec; break; }
  return f;
}

export function search(question: string, k = 5, f: Filters = {}): Hit[] {
  bm25 ??= new BM25(CHUNKS.map(c => c.passage));
  const s = bm25.scores(question);
  return CHUNKS.map((chunk, i) => ({ chunk, score: s[i] }))
    .filter(h => (!f.cv || h.chunk.cv === f.cv) && (!f.section || h.chunk.section === f.section))
    // with a cv filter every chunk of that CV is a candidate even at score 0 (python ranks the whole kept set)
    .filter(h => h.score > 0 || !!f.cv)
    .sort((a, b) => b.score - a.score || a.chunk.id - b.chunk.id)
    .slice(0, k);
}

export const OLLAMA_URL = "http://localhost:11434";
/** First installed model when a local Ollama server answers, else null. */
export async function ollamaModel(url = OLLAMA_URL): Promise<string | null> {
  try {
    const r = await fetch(`${url}/api/tags`, { signal: AbortSignal.timeout(1500) });
    const models = (await r.json()).models ?? [];
    return models.length ? models[0].name : null;
  } catch { return null; }
}

export function extractive(hits: Hit[]): string {
  if (!hits.length) return "Không tìm thấy đoạn CV phù hợp.";
  return hits.map(({ chunk: c }, i) => `[${i + 1}] ${c.name} (${c.cv}, ${SECTION_VI[c.section] ?? c.section}): `
    + c.text.split("\n").map(l => l.trim()).filter(Boolean).join(" | ").slice(0, 300)).join("\n");
}

export async function answer(question: string, k = 5, useFilters = true, model: string | null = null): Promise<Answer> {
  const kb = skillKb(question);
  if (kb) return kb;
  const filters = useFilters ? guessFilters(question) : {};
  const [query, position] = expandQuestion(question);
  let hits = search(query, k, filters);
  if (!hits.length && filters.section) { delete filters.section; hits = search(query, k, filters); }  // wrong section guess
  if (position) filters.position = position;
  if (model && hits.length) {
    const ctx = hits.map(({ chunk }, i) => `[${i + 1}] ${chunk.passage}`).join("\n\n");
    const prompt = "Bạn là trợ lý tuyển dụng. Chỉ dựa vào các đoạn CV dưới đây, trả lời ngắn gọn bằng tiếng Việt "
      + "và ghi nguồn dạng [số]. Nếu không có thông tin, nói rõ là không tìm thấy.\n\n"
      + `${ctx}\n\nCâu hỏi: ${question}\nTrả lời:`;
    try {
      const r = await fetch(`${OLLAMA_URL}/api/generate`, {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: AbortSignal.timeout(120_000),
        body: JSON.stringify({ model, prompt, stream: false, options: { temperature: 0, seed: 42 } }),
      });
      const text = String((await r.json()).response ?? "").trim();
      if (text) return { question, mode: `ollama:${model}`, filters, answer: text, hits };
    } catch { /* fall back to the extractive answer */ }
  }
  return { question, mode: "extractive", filters, answer: extractive(hits), hits };
}
