// "Hỏi đáp CV": retrieval-augmented Q&A over the CV collection index (POST /api/rag, rag/rag.py).
import { BookOpenText, Filter, MessagesSquare, Quote, Send } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge, Button, Card, CardHead, Empty, Input } from "@/components/ui";
import { useToast } from "@/components/toast";
import { api, post, SECTION_VI, type RagResponse } from "@/lib";

const EXAMPLES = ["Ứng viên nào biết Python và SQL?", "Ai có kinh nghiệm kế toán tổng hợp?",
  "Ứng viên nào có chứng chỉ IELTS?", "Kỹ năng cần cho vị trí nhân viên kinh doanh?"];

export default function Rag({ params }: { params: URLSearchParams }) {
  const toast = useToast();
  const [q, setQ] = useState("");
  const [k, setK] = useState(5);
  const [filters, setFilters] = useState(true);
  const [res, setRes] = useState<RagResponse | null>(null);
  const [loading, setLoading] = useState(false);

  async function ask(question = q) {
    if (!question.trim()) return toast("Hãy nhập câu hỏi", true);
    setQ(question); setLoading(true);
    try { setRes(await api<RagResponse>("/api/rag", post({ question, k, use_filters: filters }))); }
    catch (e) { toast((e as Error).message, true); } finally { setLoading(false); }
  }
  useEffect(() => { if (params.get("view") === "rag" && params.get("q")) ask(params.get("q")!); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const mode = res?.mode.startsWith("ollama") ? `LLM cục bộ (${res.mode.slice(7)})` : res?.mode === "skill_kb" ? "Tri thức kỹ năng theo vị trí" : "Trích đoạn (không dùng LLM)";
  const filterText = res && Object.entries(res.filters).map(([a, b]) => `${a}: ${a === "section" ? SECTION_VI[b] || b : b}`).join(" · ");

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-5 p-6">
        <div>
          <h1 className="text-lg font-semibold">Hỏi đáp trên kho CV</h1>
          <p className="text-sm text-muted-foreground">Tìm đoạn CV liên quan (BM25 + E5, hợp nhất RRF) rồi trả lời kèm nguồn trích dẫn.</p>
        </div>
        <Card className="space-y-3 p-4">
          <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); ask(); }}>
            <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Đặt câu hỏi về ứng viên, vd: Ai có kinh nghiệm React?" aria-label="Câu hỏi" className="h-11 text-base" />
            <Button type="submit" loading={loading} className="h-11"><Send />Hỏi</Button>
          </form>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
            <label className="flex items-center gap-2">Số đoạn
              <input type="range" min={1} max={10} value={k} onChange={(e) => setK(+e.target.value)} className="w-28 cursor-pointer accent-[hsl(var(--primary))]" />
              <span className="w-4 font-mono text-xs">{k}</span>
            </label>
            <label className="flex cursor-pointer items-center gap-2">
              <input type="checkbox" checked={filters} onChange={(e) => setFilters(e.target.checked)} className="size-4 cursor-pointer accent-[hsl(var(--primary))]" />
              Lọc theo CV/section đoán từ câu hỏi
            </label>
          </div>
          <div className="flex flex-wrap gap-2">
            {EXAMPLES.map((x) => (
              <button key={x} onClick={() => ask(x)} className="cursor-pointer rounded-full border px-3 py-1 text-xs text-muted-foreground transition-colors duration-150 hover:border-primary hover:text-primary">{x}</button>
            ))}
          </div>
        </Card>

        {!res ? <Card><Empty icon={<MessagesSquare />} title="Chưa có câu hỏi">Chọn một câu hỏi mẫu ở trên hoặc tự đặt câu hỏi.</Empty></Card> : (
          <div className={loading ? "space-y-4 opacity-60" : "space-y-4"} aria-busy={loading}>
            <Card>
              <CardHead title="Câu trả lời" icon={<BookOpenText />}>
                <Badge tone="primary">{mode}</Badge>
                <span className="font-mono text-xs text-muted-foreground">{res.seconds}s</span>
              </CardHead>
              <div className="space-y-2 p-4">
                {filterText && <p className="flex items-center gap-1.5 text-xs text-muted-foreground"><Filter className="size-3.5" aria-hidden />Bộ lọc: {filterText}</p>}
                <div className="whitespace-pre-wrap text-sm leading-7">{res.answer}</div>
              </div>
            </Card>
            {res.sources.length > 0 && (
              <Card>
                <CardHead title={`Nguồn (${res.sources.length})`} icon={<Quote />} />
                <ol className="divide-y">
                  {res.sources.map((s, i) => (
                    <li key={i} className="flex gap-3 p-4">
                      <span className="flex size-7 shrink-0 items-center justify-center rounded-md bg-muted font-mono text-xs font-semibold">{i + 1}</span>
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2 text-sm">
                          <b className="font-semibold">{s.name || s.cv}</b>
                          <Badge>{s.cv}</Badge>
                          <Badge tone="primary">{SECTION_VI[s.section] || s.section}</Badge>
                          <span className="ml-auto font-mono text-xs text-muted-foreground">{s.score.toFixed(4)}</span>
                        </div>
                        <p className="mt-1 line-clamp-4 whitespace-pre-line text-sm text-muted-foreground">{s.text}</p>
                      </div>
                    </li>
                  ))}
                </ol>
              </Card>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
