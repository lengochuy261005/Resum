// App shell: sidebar navigation + three views. URL keeps the view and the open CV so a refresh (or a link
// prepared for the defense demo) lands on the same screen: ?cv=12, ?view=match&jd=2&required=SQL&run=1, ?view=rag&q=...
import { Cpu, FileSearch, MessagesSquare, Users } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api, cn, type ServerStatus } from "@/lib";
import Candidates from "@/views/Candidates";
import Match from "@/views/Match";
import Rag from "@/views/Rag";

type View = "candidates" | "match" | "rag";
const NAV: [View, string, typeof Users][] = [
  ["candidates", "Ứng viên", Users], ["match", "Sàng lọc theo JD", FileSearch], ["rag", "Hỏi đáp CV", MessagesSquare]];

export default function App() {
  const params = new URLSearchParams(location.search);
  const [view, setView] = useState<View>((params.get("view") as View) || "candidates");
  const [cvId, setCvId] = useState<number | null>(params.get("cv") ? +params.get("cv")! : null);
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [offline, setOffline] = useState(false);

  // poll the worker status; faster while CVs are being extracted
  const busy = (status?.counts.queued || 0) + (status?.counts.processing || 0);
  useEffect(() => {
    let alive = true;
    const tick = () => api<ServerStatus>("/api/status")
      .then((s) => { if (alive) { setStatus(s); setOffline(false); } })
      .catch(() => alive && setOffline(true));
    tick();
    const id = setInterval(tick, busy ? 2000 : 8000);
    return () => { alive = false; clearInterval(id); };
  }, [busy]);

  useEffect(() => {
    const p = new URLSearchParams(location.search);
    p.set("view", view);
    if (view === "candidates" && cvId) p.set("cv", String(cvId)); else p.delete("cv");
    history.replaceState(null, "", `?${p}`);
  }, [view, cvId]);

  const openCv = useCallback((id: number) => { setCvId(id); setView("candidates"); }, []);
  const total = Object.values(status?.counts || {}).reduce((a, b) => a + (b || 0), 0);
  const statusKey = JSON.stringify(status?.counts) + (status?.current ?? "");

  return (
    <div className="flex h-full">
      <aside className="flex w-60 shrink-0 flex-col bg-sidebar text-slate-300">
        <div className="flex items-center gap-3 px-5 py-5">
          <div className="flex size-9 items-center justify-center rounded-md bg-primary font-mono text-sm font-semibold text-white">CV</div>
          <div>
            <div className="font-semibold leading-tight text-white">CV Hub</div>
            <div className="text-xs text-slate-400">Trích xuất & sàng lọc CV</div>
          </div>
        </div>
        <nav className="flex flex-col gap-1 px-3" aria-label="Chức năng">
          {NAV.map(([k, label, Icon]) => (
            <button key={k} onClick={() => setView(k)} aria-current={view === k ? "page" : undefined}
              className={cn("flex h-10 cursor-pointer items-center gap-3 rounded-md px-3 text-sm font-medium transition-colors duration-150",
                view === k ? "bg-white/10 text-white" : "hover:bg-white/5 hover:text-white")}>
              <Icon className={cn("size-4", view === k && "text-sky-300")} aria-hidden />{label}
            </button>
          ))}
        </nav>
        <div className="mt-auto space-y-2 border-t border-white/10 p-4 text-xs">
          <div className="flex items-center gap-2" role="status">
            <span className={cn("size-2 rounded-full", offline ? "bg-red-400" : busy ? "animate-pulse bg-amber-400" : "bg-emerald-400")} aria-hidden />
            <span className="text-slate-200">
              {offline ? "Mất kết nối máy chủ" : !status ? "Đang kết nối…" : busy ? `Đang xử lý ${busy} CV` : "Sẵn sàng"}
            </span>
            {status && <span className="ml-auto text-slate-400">{total} hồ sơ</span>}
          </div>
          {status?.models.ner && (
            <div className="flex items-start gap-2 text-slate-400" title={`YOLO: ${status.models.yolo ?? "-"}`}>
              <Cpu className="mt-px size-3.5 shrink-0" aria-hidden />
              <span className="break-all">NER: {status.models.ner}</span>
            </div>
          )}
        </div>
      </aside>
      <main className="min-w-0 flex-1">
        <div className={cn("h-full", view !== "candidates" && "hidden")}>
          <Candidates selected={cvId} onSelect={setCvId} statusKey={statusKey} />
        </div>
        <div className={cn("h-full", view !== "match" && "hidden")}><Match onOpen={openCv} params={params} /></div>
        <div className={cn("h-full", view !== "rag" && "hidden")}><Rag params={params} /></div>
      </main>
    </div>
  );
}
