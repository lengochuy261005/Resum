// "Sàng lọc theo JD": paste or pick a JD, tune weights, rank stored candidates (POST /api/match).
import { AlertTriangle, Check, ChevronDown, FileSearch, ListOrdered, Minus, SlidersHorizontal, Sparkles, Trophy } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Badge, Button, Card, CardHead, Empty, Field, Input, ScoreBar } from "@/components/ui";
import { useToast } from "@/components/toast";
import { api, cn, FACTORS, initials, post, splitList, type MatchResponse } from "@/lib";

type Sample = { name: string; text: string };
const sampleTitle = (s: Sample) => s.text.split("\n").find((l) => l.trim() && !l.startsWith("#"))?.trim() || s.name;
const sampleBody = (s: Sample) => s.text.split("\n").filter((l) => !l.startsWith("#")).join("\n").trim();

export default function Match({ onOpen, params }: { onOpen: (id: number) => void; params: URLSearchParams }) {
  const toast = useToast();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [sample, setSample] = useState("");
  const [text, setText] = useState("");
  const [required, setRequired] = useState("");
  const [important, setImportant] = useState("");
  const [top, setTop] = useState(10);
  const [weights, setWeights] = useState(() => Object.fromEntries(FACTORS.map(([k, , v]) => [k, v])) as Record<string, number>);
  const [showW, setShowW] = useState(false);
  // HR-required skills are not echoed in jd.required, so remember what was sent to mark them in the JD card
  const [res, setRes] = useState<(MatchResponse & { req: string[] }) | null>(null);
  const [running, setRunning] = useState(false);
  const autorun = useRef(false);

  async function run(body?: { text: string; required: string }) {
    const t = body?.text ?? text;
    if (!t.trim()) return toast("Hãy chọn JD mẫu hoặc dán JD", true);
    setRunning(true);
    try {
      const req = splitList(body?.required ?? required);
      const data = await api<MatchResponse>("/api/match", post({ text: t, top, weights, required: req, important: splitList(important) }));
      const lower = new Set([...data.jd.required, ...req].map((x) => x.toLowerCase()));
      setRes({ ...data, req: data.jd.skills.filter((x) => lower.has(x.toLowerCase())) });
    } catch (e) { toast((e as Error).message, true); } finally { setRunning(false); }
  }

  useEffect(() => {
    api<Sample[]>("/api/jd-samples").then((s) => {
      setSamples(s);
      if (params.get("view") !== "match" || autorun.current) return;
      autorun.current = true; // deep link ?view=match&jd=2&required=SQL&run=1
      const i = params.get("jd"), req = params.get("required") || "";
      const t = i !== null && s[+i] ? sampleBody(s[+i]) : "";
      if (i !== null) { setSample(i); setText(t); }
      if (req) setRequired(req);
      if (params.get("run") && t) run({ text: t, required: req });
    }).catch(() => { /* samples are optional */ });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const wTotal = Object.values(weights).reduce((a, b) => a + b, 0);

  return (
    <div className="flex h-full">
      <section className="w-[420px] shrink-0 space-y-4 overflow-y-auto border-r bg-card p-5" aria-label="Mô tả công việc">
        <div>
          <h1 className="text-lg font-semibold">Sàng lọc theo JD</h1>
          <p className="text-sm text-muted-foreground">Xếp hạng ứng viên đã xử lý theo mức phù hợp với mô tả công việc.</p>
        </div>
        <Field label="JD mẫu" htmlFor="jd-sample">
          <select id="jd-sample" value={sample} className="h-10 w-full cursor-pointer rounded-md border bg-card px-2 text-sm"
            onChange={(e) => { setSample(e.target.value); if (e.target.value !== "") setText(sampleBody(samples[+e.target.value])); }}>
            <option value="">— Chọn JD mẫu hoặc dán JD của bạn —</option>
            {samples.map((s, i) => <option key={s.name} value={i}>{sampleTitle(s)}</option>)}
          </select>
        </Field>
        <Field label="Nội dung JD" htmlFor="jd-text">
          <textarea id="jd-text" rows={11} value={text} onChange={(e) => setText(e.target.value)} placeholder="Dán mô tả công việc (JD) vào đây…"
            className="w-full resize-y rounded-md border bg-card p-3 text-sm leading-relaxed placeholder:text-muted-foreground/80 focus:border-primary" />
        </Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Kỹ năng bắt buộc" htmlFor="jd-req"><Input id="jd-req" value={required} onChange={(e) => setRequired(e.target.value)} placeholder="vd: SQL, Docker" /></Field>
          <Field label="Kỹ năng quan trọng" htmlFor="jd-imp"><Input id="jd-imp" value={important} onChange={(e) => setImportant(e.target.value)} placeholder="vd: Python" /></Field>
        </div>
        <div className="rounded-lg border">
          <button onClick={() => setShowW(!showW)} aria-expanded={showW}
            className="flex h-11 w-full cursor-pointer items-center gap-2 px-3 text-sm font-medium hover:bg-muted">
            <SlidersHorizontal className="size-4 text-primary" aria-hidden />Trọng số chấm điểm
            <ChevronDown className={cn("ml-auto size-4 transition-transform duration-200", showW && "rotate-180")} aria-hidden />
          </button>
          {showW && (
            <div className="space-y-2 border-t p-3">
              {FACTORS.map(([k, label]) => (
                <label key={k} className="grid grid-cols-[110px_1fr_44px] items-center gap-3 text-sm">
                  <span>{label}</span>
                  <input type="range" min={0} max={100} value={weights[k]} className="cursor-pointer accent-[hsl(var(--primary))]"
                    onChange={(e) => setWeights({ ...weights, [k]: +e.target.value })} />
                  <span className="text-right font-mono text-xs text-muted-foreground">{wTotal ? Math.round((weights[k] / wTotal) * 100) : 0}%</span>
                </label>
              ))}
            </div>
          )}
        </div>
        <div className="flex items-end gap-3">
          <Field label="Số ứng viên" htmlFor="jd-top"><Input id="jd-top" type="number" min={1} max={100} value={top} onChange={(e) => setTop(+e.target.value || 10)} className="w-24" /></Field>
          <Button className="flex-1" loading={running} onClick={() => run()}><Sparkles />{running ? "Đang chấm điểm…" : "Tìm ứng viên phù hợp"}</Button>
        </div>
        <p className="text-xs leading-relaxed text-muted-foreground">
          Điểm = tổng có trọng số của kỹ năng khớp, độ tương đồng ngữ nghĩa (E5), số năm kinh nghiệm, vị trí, bằng cấp và ngoại ngữ.
          Thiếu kỹ năng bắt buộc sẽ bị trừ điểm.
        </p>
      </section>

      <section className="min-w-0 flex-1 overflow-y-auto" aria-label="Kết quả xếp hạng" aria-busy={running}>
        {!res ? <Empty icon={<FileSearch />} title="Chưa có kết quả">Chọn một JD mẫu hoặc dán JD, rồi bấm “Tìm ứng viên phù hợp”.</Empty> : (
          <div className={cn("mx-auto max-w-5xl space-y-4 p-6 transition-opacity", running && "opacity-60")}>
            <Card>
              <CardHead title={res.jd.title || "JD"} icon={<ListOrdered />}>
                <span className="font-mono text-xs text-muted-foreground">{res.results.length} ứng viên · {res.seconds}s</span>
              </CardHead>
              <div className="space-y-2 p-4 text-sm">
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
                  {res.jd.position && <span>Nhóm vị trí: <b className="font-medium text-foreground">{res.jd.position}</b></span>}
                  {res.jd.min_years > 0 && <span>Tối thiểu <b className="font-medium text-foreground">{res.jd.min_years} năm</b></span>}
                  {res.jd.languages.length > 0 && <span>Ngoại ngữ: <b className="font-medium text-foreground">{res.jd.languages.join(", ")}</b></span>}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {res.jd.skills.map((s) => <Badge key={s} tone={res.req.includes(s) ? "warning" : "neutral"}>{res.req.includes(s) && "Bắt buộc · "}{s}</Badge>)}
                  {!res.jd.skills.length && <span className="text-muted-foreground">Không tìm thấy kỹ năng trong JD</span>}
                </div>
              </div>
            </Card>
            <ol className="space-y-3">
              {res.results.map((r, i) => (
                <li key={r.id}>
                  <Card className="cursor-pointer p-4 transition-colors duration-150 hover:border-primary/50" onClick={() => onOpen(r.id)}
                    role="button" tabIndex={0} onKeyDown={(e) => e.key === "Enter" && onOpen(r.id)} aria-label={`Mở hồ sơ ${r.name || r.filename}`}>
                    <div className="flex items-center gap-4">
                      <div className={cn("flex size-9 shrink-0 items-center justify-center rounded-md font-mono text-sm font-semibold",
                        i === 0 ? "bg-primary text-white" : "bg-muted text-muted-foreground")}>
                        {i === 0 ? <Trophy className="size-4" aria-label="Hạng 1" /> : i + 1}
                      </div>
                      <div className="flex size-10 shrink-0 items-center justify-center rounded-full bg-primary/10 text-sm font-semibold text-primary" aria-hidden>{initials(r.name)}</div>
                      <div className="min-w-0 flex-1">
                        <div className="truncate font-semibold">{r.name || r.filename}</div>
                        <div className="truncate text-sm text-muted-foreground">{[r.job_title, `${r.experience_years ?? 0} năm KN`].filter(Boolean).join(" · ")}</div>
                      </div>
                      <div className="w-36 text-right">
                        <div><span className="font-mono text-2xl font-semibold">{Math.round(r.score * 100)}</span><span className="text-sm text-muted-foreground">/100</span></div>
                        <ScoreBar value={r.score} className="mt-1" />
                      </div>
                    </div>
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {r.matched.map((s) => <Badge key={s} tone="success"><Check className="size-3" aria-hidden />{s}</Badge>)}
                      {r.missing.map((s) => r.missing_required.includes(s)
                        ? <Badge key={s} tone="danger"><AlertTriangle className="size-3" aria-hidden />Thiếu bắt buộc: {s}</Badge>
                        : <Badge key={s}><Minus className="size-3" aria-hidden />{s}</Badge>)}
                    </div>
                    <div className="mt-3 grid grid-cols-3 gap-x-5 gap-y-2 lg:grid-cols-6">
                      {FACTORS.map(([k, label]) => (
                        <div key={k} className="text-xs">
                          <div className="mb-1 flex justify-between text-muted-foreground"><span>{label}</span><span className="font-mono">{Math.round((r.parts[k] || 0) * 100)}</span></div>
                          <ScoreBar value={r.parts[k] || 0} />
                        </div>
                      ))}
                    </div>
                  </Card>
                </li>
              ))}
            </ol>
          </div>
        )}
      </section>
    </div>
  );
}
