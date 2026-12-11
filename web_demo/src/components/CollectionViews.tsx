// Views over the whole CV collection (290 parsed CVs bundled in collectionData.ts):
//   JdRankView  rank every CV against a JD (match/jd.py), with the Python E5 ranking for the sample JDs
//   RagView     question answering over the CV chunks (rag/rag.py), BM25 + filters, optional local Ollama
import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { FACTORS, normalizeWeights, rankCollection, type RankedCV, type Weights } from "@/lib/match";
import { FACTOR_VI, FactorBars, SkillPicker, WeightEditor, defaultPercents, pct } from "@/components/MatchControls";
import { MATCH } from "@/lib/matchData";
import { COLLECTION } from "@/lib/collectionData";
import { CHUNKS, SECTION_VI, answer, ollamaModel, type Answer } from "@/lib/rag";

const DEGREE = ["—", "THPT", "Cao đẳng / trung cấp", "Đại học", "Thạc sĩ", "Tiến sĩ"];
const jdLabel = (k: string) => k.replace(/^jd_\d+_/, "").replace(/_/g, " ");

/** All chunks of one CV, in order: lets a ranked row or a RAG source be opened in place. */
function CvSections({ cv }: { cv: string }) {
  const secs = CHUNKS.filter(c => c.cv === cv);
  return (
    <div className="grid gap-2 border-t bg-muted/30 px-3 py-2 text-xs">
      {secs.map(c => (
        <div key={c.id}>
          <div className="font-semibold">{SECTION_VI[c.section] ?? c.section}</div>
          <div className="whitespace-pre-line text-muted-foreground">{c.text}</div>
        </div>
      ))}
    </div>
  );
}

function Panel({ title, children, right }: { title: string; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <section className="min-w-0 rounded-lg border bg-card">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2">
        <h2 className="text-sm font-semibold">{title}</h2>{right}
      </div>
      {children}
    </section>
  );
}

function MetricTable({ rows, cols }: { rows: [string, Record<string, number>][]; cols: string[] }) {
  const best = Object.fromEntries(cols.map(c => [c, Math.max(...rows.map(([, r]) => r[c] ?? 0))]));
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs tabular-nums">
        <thead><tr className="text-muted-foreground"><th className="px-3 py-1.5 text-left font-medium">Biến thể</th>
          {cols.map(c => <th key={c} className="px-2 py-1.5 text-right font-medium">{c}</th>)}</tr></thead>
        <tbody>{rows.map(([name, r]) => (
          <tr key={name} className="border-t">
            <td className="mono px-3 py-1.5">{name}</td>
            {cols.map(c => <td key={c} className={`px-2 py-1.5 text-right ${r[c] === best[c] ? "font-semibold" : ""}`}>{r[c]?.toFixed(3)}</td>)}
          </tr>))}
        </tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------------------------------------------- JD ranking
export function JdRankView() {
  const samples = Object.keys(MATCH.jd_samples) as (keyof typeof MATCH.jd_samples)[];
  const [jd, setJdText] = useState<string>(MATCH.jd_samples[samples[0]]);
  const [engine, setEngine] = useState<"web" | "e5">("e5");
  const [open, setOpen] = useState<string | null>(null);
  const [wts, setWts] = useState<Weights>(defaultPercents);
  // HR choices; null = what the JD text says. Reset when the JD changes.
  const [hrSkills, setHrSkills] = useState<{ important: string[]; required: string[] } | null>(null);
  const setJd = (t: string) => { setJdText(t); setHrSkills(null); setOpen(null); };
  const sample = samples.find(k => MATCH.jd_samples[k] === jd);
  const e5 = sample ? (COLLECTION.e5 as Record<string, Record<string, number>>)[sample] : undefined;
  const useE5 = engine === "e5" && !!e5;

  const { parsed, weights, rows } = useMemo(() => {
    if (!jd.trim()) return { parsed: null, weights: normalizeWeights(wts), rows: [] as RankedCV[] };
    const r = rankCollection(jd, 20, { weights: wts, ...(hrSkills ?? {}) }, useE5 ? e5 : undefined);
    return { parsed: r.jd, weights: r.weights, rows: r.results };
  }, [jd, wts, hrSkills, useE5, e5]);

  const m = COLLECTION.eval.match, sim = COLLECTION.eval.similar;
  const semLabel = useE5 ? "Nội dung (E5)" : "Nội dung (trùng từ)";
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,440px)_minmax(0,1fr)]">
      <div className="grid gap-4">
        <Panel title="Mô tả công việc (JD)">
          <div className="grid gap-3 p-3">
            <div className="flex flex-wrap gap-1.5">
              {samples.map(k => (
                <Button key={k} size="sm" variant={jd === MATCH.jd_samples[k] ? "default" : "outline"} onClick={() => setJd(MATCH.jd_samples[k])}>{jdLabel(k)}</Button>
              ))}
            </div>
            <textarea value={jd} onChange={e => setJd(e.target.value)} rows={10} aria-label="Mô tả công việc (JD)"
              placeholder="Dán mô tả công việc (JD) vào đây" className="w-full rounded-md border bg-background p-2 text-sm leading-relaxed" />
            {parsed && (
              <dl className="grid gap-1.5 text-sm">
                <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-2"><dt className="text-muted-foreground">Chức danh</dt><dd className="font-medium">{parsed.title}</dd></div>
                <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-2"><dt className="text-muted-foreground">Vị trí chuẩn</dt>
                  <dd>{parsed.position ? `${parsed.position} · ${(MATCH.industries as Record<string, string>)[parsed.industry]}` : "chưa nhận ra"}</dd></div>
                <div className="grid grid-cols-[110px_minmax(0,1fr)] gap-2"><dt className="text-muted-foreground">Yêu cầu</dt>
                  <dd>{parsed.minYears ? `tối thiểu ${parsed.minYears} năm` : "không ghi số năm"} · {DEGREE[parsed.degreeLevel]}
                    {parsed.languages.length ? ` · ${parsed.languages.join(", ")}` : ""}</dd></div>
              </dl>
            )}
          </div>
        </Panel>
        {parsed && (
          <Panel title={`Kỹ năng của JD (${parsed.skills.length})`}
            right={hrSkills && <button type="button" className="rounded border px-2 py-1 text-xs hover:bg-muted" onClick={() => setHrSkills(null)}>Về theo JD</button>}>
            <div className="p-3"><SkillPicker jd={parsed} onChange={(important, required) => setHrSkills({ important, required })} /></div>
          </Panel>
        )}
        <Panel title="Trọng số từng yếu tố (HR tự điền)">
          <div className="p-3"><WeightEditor value={wts} onChange={setWts} /></div>
        </Panel>
        <Panel title="Đánh giá xếp hạng (match.evaluate --proxy)">
          <MetricTable cols={["P@5", "P@10", "nDCG@5", "nDCG@10", "MRR"]}
            rows={Object.entries(m.variants).map(([k, v]) => [k, v as unknown as Record<string, number>])} />
          <p className="px-3 py-2 text-xs leading-relaxed text-muted-foreground">
            Nhãn proxy: CV liên quan khi chức danh chứa từ khóa của JD ({Object.values(m.relevant_per_jd).reduce((a, b) => a + b, 0)} cặp liên quan trên {Object.keys(m.relevant_per_jd).length} JD).
            Nhãn lấy từ chức danh nên các biến thể có yếu tố chức danh (factors_no_semantic, full) được lợi sẵn; chỉ dùng để so sánh sơ bộ, kết quả báo cáo cần nhãn người gán.
            {sim && ` Gần trùng: ${sim.n_flagged} CV trong ${sim.n_groups} nhóm (Jaccard ≥ ${sim.threshold}).`}
          </p>
        </Panel>
      </div>

      <Panel title={`Ứng viên phù hợp nhất (${rows.length} / ${COLLECTION.cvs.length} CV)`}
        right={
          <div className="flex items-center rounded-md border p-0.5" role="group" aria-label="Cách tính điểm nội dung">
            {(["e5", "web"] as const).map(k => (
              <button key={k} type="button" aria-pressed={engine === k} disabled={k === "e5" && !e5}
                title={k === "e5" && !e5 ? "Chỉ có cho JD mẫu, sau khi chạy scripts/make_collection_data.py với mô hình E5" : undefined}
                onClick={() => setEngine(k)}
                className={`rounded px-2.5 py-1 text-xs font-medium transition-colors disabled:opacity-40 ${engine === k && (k === "web" || e5) || (k === "web" && !e5) ? "bg-primary text-primary-foreground" : "hover:bg-muted"}`}>
                {k === "e5" ? "Nội dung: E5" : "Nội dung: trùng từ"}
              </button>
            ))}
          </div>
        }>
        <ol className="divide-y">
          {rows.map((r, i) => (
            <li key={r.cv}>
              <button type="button" onClick={() => setOpen(open === r.cv ? null : r.cv)} aria-expanded={open === r.cv}
                className="grid w-full grid-cols-[2rem_minmax(0,1fr)_auto] items-start gap-2 px-3 py-2 text-left hover:bg-muted/40">
                <span className="mono pt-0.5 text-xs text-muted-foreground">{i + 1}.</span>
                <span className="min-w-0">
                  <span className="block truncate text-sm font-medium">{r.name || r.cv} <span className="mono text-xs font-normal text-muted-foreground">{r.file}</span></span>
                  <span className="block truncate text-xs text-muted-foreground">{r.jobTitle || "—"} · {r.years} năm · {DEGREE[r.degree]}</span>
                  <span className="mt-1 flex flex-wrap gap-1">
                    {r.missingRequired.length > 0 && <Badge variant="outline" className="border-red-500 text-red-700 dark:text-red-300">Thiếu bắt buộc: {r.missingRequired.join(", ")}</Badge>}
                    {r.dupOf && r.dupOf !== r.cv && <Badge variant="outline" className="border-amber-500 text-amber-700 dark:text-amber-300">Gần trùng {r.dupOf}</Badge>}
                    {r.dupOf === r.cv && <Badge variant="outline" className="border-amber-500 text-amber-700 dark:text-amber-300">Có CV gần trùng</Badge>}
                    {r.matched.map(s => <Badge key={s}>{s}</Badge>)}
                    {r.missing.map(s => <Badge key={s} variant="outline" className="opacity-60 line-through">{s}</Badge>)}
                  </span>
                </span>
                <span className="text-right">
                  <span className="block text-lg font-semibold tabular-nums">{pct(r.score)}</span>
                  <span className="block text-[11px] tabular-nums text-muted-foreground">KN {pct(r.parts.skills)} · ND {pct(r.parts.semantic)}</span>
                </span>
              </button>
              {open === r.cv && (
                <>
                  <div className="border-t bg-muted/30 px-3 py-2"><FactorBars parts={r.parts} weights={weights} semanticLabel={semLabel} /></div>
                  <CvSections cv={r.cv} />
                </>
              )}
            </li>
          ))}
        </ol>
        <p className="border-t px-3 py-2 text-xs leading-relaxed text-muted-foreground">
          Điểm chung = {FACTORS.filter(k => weights[k] > 0).map(k => `${pct(weights[k])} ${FACTOR_VI[k].toLowerCase()}`).join(" + ")}
          {parsed?.required.length ? `, nhân hệ số phạt khi thiếu kỹ năng bắt buộc` : ""}.
          Bằng điểm thì xếp theo: ít thiếu kỹ năng bắt buộc hơn, điểm kỹ năng, điểm chức danh, số năm kinh nghiệm.
          {useE5 ? " Nội dung là embedding multilingual-E5 tính sẵn bằng Python cho JD mẫu." : " Nội dung là độ trùng từ giữa JD và hồ sơ CV, chuẩn hóa min-max trên toàn kho."}
          {" "}Bấm một ứng viên để xem điểm từng yếu tố và các phần của CV.
        </p>
      </Panel>
    </div>
  );
}

// ------------------------------------------------------------------------------------------- RAG
const SAMPLE_Q = [
  "Vị trí kế toán tổng hợp cần kỹ năng gì?",
  "Tìm ứng viên phù hợp vị trí thiết kế đồ họa",
  "Ứng viên nào biết Photoshop và Illustrator?",
  "CV_12 học trường nào?",
  "Ai có chứng chỉ IELTS?",
  "Ứng viên nào từng làm kế toán?",
  "CV_197 từng làm ở công ty nào?",
];

export function RagView() {
  const [q, setQ] = useState(SAMPLE_Q[0]);
  const [k, setK] = useState(5);
  const [useFilters, setUseFilters] = useState(true);
  const [model, setModel] = useState<string | null | undefined>(undefined);   // undefined = still checking
  const [useLlm, setUseLlm] = useState(true);
  const [res, setRes] = useState<Answer | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState<number | null>(null);

  useEffect(() => { ollamaModel().then(setModel); }, []);
  const ask = async (question = q) => {
    if (!question.trim()) return;
    setBusy(true); setOpen(null);
    try { setRes(await answer(question, k, useFilters, useLlm ? model ?? null : null)); } finally { setBusy(false); }
  };
  useEffect(() => { ask(); }, []);   // eslint-disable-line react-hooks/exhaustive-deps

  const e = COLLECTION.eval.rag;
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,420px)]">
      <div className="grid gap-4">
        <Panel title={`Hỏi đáp trên ${COLLECTION.cvs.length} CV (${CHUNKS.length} đoạn)`}
          right={<span className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <span className={`h-2 w-2 rounded-full ${model ? "bg-emerald-500" : "bg-muted-foreground/40"}`} />
            {model === undefined ? "Đang tìm Ollama…" : model ? `Ollama: ${model}` : "Không có Ollama · trả lời trích xuất"}
          </span>}>
          <form className="grid gap-3 p-3" onSubmit={ev => { ev.preventDefault(); ask(); }}>
            <div className="flex gap-2">
              <input value={q} onChange={ev => setQ(ev.target.value)} aria-label="Câu hỏi" placeholder="Ví dụ: Ứng viên nào biết Python?"
                className="h-9 min-w-0 flex-1 rounded-md border bg-background px-3 text-sm" />
              <Button type="submit" disabled={busy}>{busy ? "Đang tìm…" : "Hỏi"}</Button>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_Q.map(s => <Button key={s} type="button" size="sm" variant="outline" className="h-7 text-xs" onClick={() => { setQ(s); ask(s); }}>{s}</Button>)}
            </div>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
              <label className="flex items-center gap-1.5">Số đoạn
                <select value={k} onChange={ev => setK(+ev.target.value)} className="h-7 rounded border bg-background px-1">
                  {[3, 5, 10].map(n => <option key={n}>{n}</option>)}
                </select></label>
              <label className="flex items-center gap-1.5"><input type="checkbox" checked={useFilters} onChange={ev => setUseFilters(ev.target.checked)} />
                Lọc theo "CV_n" và loại phần đoán từ câu hỏi</label>
              {model && <label className="flex items-center gap-1.5"><input type="checkbox" checked={useLlm} onChange={ev => setUseLlm(ev.target.checked)} />
                Dùng Ollama viết câu trả lời</label>}
            </div>
          </form>
        </Panel>

        {res && (
          <Panel title="Câu trả lời" right={<span className="flex flex-wrap gap-1">
            <Badge variant="outline">{res.mode === "extractive" ? "trích xuất" : res.mode === "skill_kb" ? "bộ skill theo vị trí" : res.mode}</Badge>
            {res.filters.position && <Badge variant="outline">vị trí = {res.filters.position}</Badge>}
            {res.filters.cv && <Badge variant="outline">cv = {res.filters.cv}</Badge>}
            {res.filters.section && <Badge variant="outline">phần = {SECTION_VI[res.filters.section]}</Badge>}
          </span>}>
            <div className="whitespace-pre-line p-3 text-sm leading-relaxed">{res.answer}</div>
            <ol className="divide-y border-t">
              {res.hits.map((h, i) => (
                <li key={h.chunk.id}>
                  <button type="button" onClick={() => setOpen(open === h.chunk.id ? null : h.chunk.id)} aria-expanded={open === h.chunk.id}
                    className="grid w-full grid-cols-[2rem_minmax(0,1fr)_auto] gap-2 px-3 py-2 text-left hover:bg-muted/40">
                    <span className="mono text-xs text-muted-foreground">[{i + 1}]</span>
                    <span className="min-w-0">
                      <span className="block text-sm font-medium">{h.chunk.name} <span className="mono text-xs font-normal text-muted-foreground">{h.chunk.cv} · {SECTION_VI[h.chunk.section] ?? h.chunk.section}</span></span>
                      <span className="line-clamp-3 whitespace-pre-line text-xs text-muted-foreground">{h.chunk.text}</span>
                    </span>
                    <span className="mono text-xs tabular-nums text-muted-foreground">{h.score.toFixed(2)}</span>
                  </button>
                  {open === h.chunk.id && <CvSections cv={h.chunk.cv} />}
                </li>
              ))}
            </ol>
          </Panel>
        )}
      </div>

      <Panel title="Đánh giá truy xuất (rag.evaluate)">
        <MetricTable cols={["R@1", "R@5", "R@10", "MRR"]} rows={Object.entries(e.all).map(([kk, v]) => [kk, v as unknown as Record<string, number>])} />
        <p className="px-3 py-2 text-xs leading-relaxed text-muted-foreground">
          {e.n_questions} câu hỏi tự sinh từ bản ghi CV ({Object.entries(e.by_type).map(([t, n]) => `${t} ${n}`).join(", ")}), seed 42.
          Bản web dùng <span className="mono">bm25+filters</span>; bản Python có thêm embedding E5 (<span className="mono">hybrid+filters</span>).
          Câu hỏi "vị trí X cần kỹ năng gì" được trả lời từ bộ skill đa ngành ({MATCH.positions.length} vị trí); câu "tìm ứng viên phù hợp vị trí X" được thêm kỹ năng cốt lõi của vị trí trước khi truy xuất.
          Bấm một nguồn để xem toàn bộ CV đó.
        </p>
      </Panel>
    </div>
  );
}
