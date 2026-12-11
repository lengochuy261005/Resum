// "Ứng viên": upload CVs, filter the list, open a profile, correct the extracted fields.
import {
  BadgeCheck, Braces, Briefcase, Download, ExternalLink, FileText, Inbox, Loader2, Mail, Phone, RefreshCw, RotateCcw,
  Save, Search, Tags, Trash2, UploadCloud, UserRound, X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Badge, Button, Card, CardHead, Empty, Field, Input } from "@/components/ui";
import { useToast } from "@/components/toast";
import {
  api, cn, initials, post, SECTION_VI, splitList, STATUS_VI, TYPE_VI, type CvDetail, type CvSummary, type Status,
} from "@/lib";

const ACCEPT = ".pdf,.docx,.png,.jpg,.jpeg,.bmp,.webp,.tif,.tiff";
const STATUS_TONE = { done: "success", queued: "neutral", processing: "warning", error: "danger" } as const;

export function StatusBadge({ s, verified }: { s: Status; verified?: boolean }) {
  if (verified) return <Badge tone="primary"><BadgeCheck className="size-3" aria-hidden />Đã kiểm tra</Badge>;
  return (
    <Badge tone={STATUS_TONE[s]}>
      {s === "processing" && <Loader2 className="size-3 animate-spin" aria-hidden />}{STATUS_VI[s] || s}
    </Badge>
  );
}

export default function Candidates({ selected, onSelect, statusKey }:
  { selected: number | null; onSelect: (id: number | null) => void; statusKey: string }) {
  const toast = useToast();
  const [list, setList] = useState<CvSummary[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [q, setQ] = useState("");
  const [minYears, setMinYears] = useState("");
  const [status, setStatus] = useState("");
  const [uploading, setUploading] = useState(false);
  const [over, setOver] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    const p = new URLSearchParams({ q, min_years: minYears || "0", status });
    try { setList(await api<CvSummary[]>(`/api/cvs?${p}`)); setLoaded(true); } catch { /* status bar shows offline */ }
  }, [q, minYears, status]);

  useEffect(() => { const t = setTimeout(load, 200); return () => clearTimeout(t); }, [load, statusKey]);

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    const fd = new FormData();
    [...files].forEach((f) => fd.append("files", f));
    setUploading(true);
    try {
      const res = await api<{ id?: number; duplicate?: boolean; error?: string }[]>("/api/cvs", { method: "POST", body: fd });
      const ok = res.filter((r) => r.id && !r.duplicate).length, dup = res.filter((r) => r.duplicate).length;
      const bad = res.filter((r) => r.error);
      toast(`Đã nhận ${ok} CV` + (dup ? `, ${dup} CV đã có sẵn` : "") + (bad.length ? `, ${bad.length} tệp bị từ chối: ${bad[0].error}` : ""), !!bad.length && !ok);
      const first = res.find((r) => r.id);
      if (first?.id) onSelect(first.id);
      load();
    } catch (e) { toast(`Tải lên thất bại: ${(e as Error).message}`, true); } finally { setUploading(false); }
  }

  return (
    <div className="flex h-full">
      <section className="flex w-[380px] shrink-0 flex-col border-r bg-card" aria-label="Danh sách hồ sơ">
        <div className="space-y-3 border-b p-4">
          <label
            onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); upload(e.dataTransfer.files); }}
            className={cn("flex cursor-pointer flex-col items-center gap-1 rounded-lg border-2 border-dashed px-4 py-5 text-center transition-colors duration-150",
              over ? "border-primary bg-accent" : "border-border hover:border-primary/60 hover:bg-muted")}>
            <input ref={fileRef} type="file" multiple accept={ACCEPT} className="sr-only"
              onChange={(e) => { upload(e.target.files); e.target.value = ""; }} />
            {uploading ? <Loader2 className="size-6 animate-spin text-primary" aria-hidden /> : <UploadCloud className="size-6 text-primary" aria-hidden />}
            <span className="text-sm font-semibold">{uploading ? "Đang tải lên…" : "Kéo thả CV vào đây"}</span>
            <span className="text-xs text-muted-foreground">hoặc bấm để chọn · PDF, DOCX, ảnh scan · ≤ 20 MB</span>
          </label>
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <Input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Tìm tên, vị trí, email, kỹ năng…" aria-label="Tìm hồ sơ" className="pl-9" />
          </div>
          <div className="flex gap-2">
            <Input type="number" min={0} step={0.5} value={minYears} onChange={(e) => setMinYears(e.target.value)}
              placeholder="≥ năm KN" aria-label="Số năm kinh nghiệm tối thiểu" className="w-28" />
            <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Trạng thái"
              className="h-10 flex-1 cursor-pointer rounded-md border bg-card px-2 text-sm">
              <option value="">Mọi trạng thái</option>
              {Object.entries(STATUS_VI).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </div>
        </div>
        <div className="flex items-center justify-between px-4 py-2 text-xs text-muted-foreground">
          <span>{list.length} hồ sơ</span>
          <span className="flex items-center gap-1">
            <Download className="size-3.5" aria-hidden />Xuất
            <a className="font-medium text-primary hover:underline" href="/api/export?format=csv">CSV</a>·
            <a className="font-medium text-primary hover:underline" href="/api/export?format=jsonl">JSONL</a>
          </span>
        </div>
        <ul className="flex-1 overflow-y-auto px-2 pb-3">
          {list.map((c) => (
            <li key={c.id}>
              <button onClick={() => onSelect(c.id)} aria-current={c.id === selected ? "true" : undefined}
                className={cn("mb-1 flex w-full cursor-pointer gap-3 rounded-md border px-3 py-2.5 text-left transition-colors duration-150",
                  c.id === selected ? "border-primary/40 bg-accent" : "border-transparent hover:bg-muted")}>
                <div className="flex size-9 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs font-semibold text-primary" aria-hidden>
                  {c.status === "done" ? initials(c.name) : <FileText className="size-4" />}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate font-medium">{c.name || c.filename}</span>
                    <span className="ml-auto"><StatusBadge s={c.status} verified={c.verified} /></span>
                  </div>
                  <div className="truncate text-xs text-muted-foreground">
                    {[c.job_title, c.status === "done" && c.experience_years != null ? `${c.experience_years} năm KN` : null, c.email]
                      .filter(Boolean).join(" · ") || c.filename}
                  </div>
                  {c.skills.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {c.skills.slice(0, 4).map((s) => <span key={s} className="rounded bg-muted px-1.5 py-0.5 text-[11px] text-muted-foreground">{s}</span>)}
                      {c.skills.length > 4 && <span className="px-1 text-[11px] text-muted-foreground">+{c.skills.length - 4}</span>}
                    </div>
                  )}
                </div>
              </button>
            </li>
          ))}
          {loaded && !list.length && <li className="p-6 text-center text-sm text-muted-foreground">Chưa có hồ sơ nào khớp.</li>}
        </ul>
      </section>
      <section className="min-w-0 flex-1 overflow-y-auto" aria-label="Chi tiết hồ sơ">
        {selected ? <Detail key={selected} id={selected} statusKey={statusKey} onChanged={load} onDeleted={() => { onSelect(null); load(); }} />
          : <Empty icon={<Inbox />} title="Chưa chọn hồ sơ">
              Tải CV lên ở cột bên trái. Hệ thống tự tách các phần (học vấn, kinh nghiệm, kỹ năng…), nhận dạng họ tên, trường,
              công ty, vị trí, kỹ năng, chứng chỉ và trích email, số điện thoại. Bạn có thể sửa lại trước khi dùng.
            </Empty>}
      </section>
    </div>
  );
}

// ------------------------------------------------------------------ detail
function Detail({ id, statusKey, onChanged, onDeleted }: { id: number; statusKey: string; onChanged: () => void; onDeleted: () => void }) {
  const toast = useToast();
  const [d, setD] = useState<CvDetail | null>(null);
  const [err, setErr] = useState("");
  const busy = d ? ["queued", "processing"].includes(d.status) : false;

  const load = useCallback(() => api<CvDetail>(`/api/cvs/${id}`).then(setD).catch((e) => setErr(e.message)), [id]);
  // refresh while extraction runs; stop once done so HR edits in progress are not overwritten
  useEffect(() => { if (!d || busy) load(); }, [statusKey]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { load(); }, [load]);

  if (err) return <Empty icon={<X />} title="Không mở được hồ sơ">{err}</Empty>;
  if (!d) return <div className="flex h-full items-center justify-center"><Loader2 className="size-6 animate-spin text-primary" aria-label="Đang tải" /></div>;

  const r = d.record || {};
  const act = async (fn: () => Promise<CvDetail | unknown>, msg: string) => {
    try { const x = await fn(); if (x && (x as CvDetail).record) setD(x as CvDetail); else await load(); onChanged(); toast(msg); }
    catch (e) { toast((e as Error).message, true); }
  };
  const remove = async () => {
    if (!confirm(`Xóa hồ sơ "${r.name || d.filename}" và tệp gốc? Không thể hoàn tác.`)) return;
    try { await api(`/api/cvs/${d.id}`, { method: "DELETE" }); toast("Đã xóa hồ sơ"); onDeleted(); }
    catch (e) { toast((e as Error).message, true); }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-5 p-6">
      <header className="flex flex-wrap items-start gap-4">
        <div className="flex size-14 shrink-0 items-center justify-center rounded-full bg-primary text-lg font-semibold text-white" aria-hidden>
          {d.status === "done" ? initials(r.name) : <FileText className="size-6" />}
        </div>
        <div className="min-w-0 flex-1">
          <h1 className="truncate text-2xl font-semibold tracking-tight">{r.name || d.filename}</h1>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
            {r.job_title && <span className="flex items-center gap-1"><Briefcase className="size-3.5" aria-hidden />{r.job_title}</span>}
            <StatusBadge s={d.status} />
            {d.verified && <StatusBadge s={d.status} verified />}
            {r.layout_source && <Badge tone="primary" title="Nguồn tách section">Tách section: {r.layout_source.toUpperCase()}</Badge>}
            <span className="truncate text-xs">{d.filename}</span>
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={() => window.open(`/api/cvs/${d.id}/file`, "_blank")}><ExternalLink />Tệp gốc</Button>
          <Button variant="outline" size="sm" disabled={busy}
            onClick={() => act(() => api(`/api/cvs/${d.id}/reprocess`, { method: "POST" }), "Đã đưa vào hàng đợi xử lý lại")}><RefreshCw />Xử lý lại</Button>
          <Button variant="danger" size="sm" onClick={remove}><Trash2 />Xóa</Button>
        </div>
      </header>

      {d.status === "error" && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive" role="alert">Lỗi: {d.error}</div>
      )}
      {busy ? (
        <Card className="flex items-center gap-3 p-6 text-sm text-muted-foreground">
          <Loader2 className="size-5 animate-spin text-primary" aria-hidden />
          Đang trích xuất (tách section → OCR nếu cần → PhoBERT-CRF NER)… trang tự cập nhật khi xong.
        </Card>
      ) : d.status === "done" && (
        <div className="grid gap-5 xl:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <ProfileForm key={JSON.stringify(d.edits)} d={d} onSave={(body, msg) => act(() => api(`/api/cvs/${d.id}`, post(body, "PATCH")), msg)}
            onReset={() => act(() => api(`/api/cvs/${d.id}/reset`, { method: "POST" }), "Đã khôi phục kết quả trích xuất")} />
          <Extraction d={d} />
        </div>
      )}
    </div>
  );
}

function ProfileForm({ d, onSave, onReset }: { d: CvDetail; onSave: (body: object, msg: string) => void; onReset: () => void }) {
  const toast = useToast();
  const r = d.record, c = r.contacts || {};
  const [f, setF] = useState(() => ({
    name: r.name || "", title: r.job_title || "", email: (c.email || []).join(", "), phone: (c.phone || []).join(", "),
    url: (c.url || []).join(", "), years: String(r.experience_years ?? 0), note: d.note || "",
  }));
  const [skills, setSkills] = useState<string[]>(r.skills || []);
  const [skill, setSkill] = useState("");
  const set = (k: keyof typeof f) => (e: React.ChangeEvent<HTMLInputElement>) => setF({ ...f, [k]: e.target.value });
  const edited = (k: string) => k in (d.edits || {}) && <Badge tone="warning" className="normal-case tracking-normal">đã sửa</Badge>;

  function save() {
    const body: Record<string, unknown> = {};
    const years = parseFloat(f.years);
    if (f.name.trim() !== (r.name || "")) body.name = f.name.trim();
    if (f.title.trim() !== (r.job_title || "")) body.job_title = f.title.trim();
    if (!Number.isNaN(years) && years !== r.experience_years) body.experience_years = years;
    const contacts = { ...c, email: splitList(f.email), phone: splitList(f.phone), url: splitList(f.url) };
    if (JSON.stringify(contacts) !== JSON.stringify({ ...c, email: c.email || [], phone: c.phone || [], url: c.url || [] })) body.contacts = contacts;
    if (JSON.stringify(skills) !== JSON.stringify(r.skills || [])) body.skills = skills;
    if (f.note !== (d.note || "")) body.note = f.note;
    if (!Object.keys(body).length) return toast("Không có thay đổi");
    onSave(body, "Đã lưu thay đổi");
  }
  const addSkill = () => { const v = skill.trim(); if (v && !skills.includes(v)) setSkills([...skills, v]); setSkill(""); };

  return (
    <Card>
      <CardHead title="Thông tin trích xuất" icon={<UserRound />}>
        {Object.keys(d.edits || {}).length > 0 && <Badge tone="warning">HR đã chỉnh sửa</Badge>}
      </CardHead>
      <div className="space-y-4 p-4">
        <Field label={<>Họ tên {edited("name")}</>} htmlFor="f-name"><Input id="f-name" value={f.name} onChange={set("name")} /></Field>
        <Field label={<>Vị trí {edited("job_title")}</>} htmlFor="f-title"><Input id="f-title" value={f.title} onChange={set("title")} /></Field>
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label={<><Mail className="size-3.5" aria-hidden />Email {edited("contacts")}</>} htmlFor="f-email"><Input id="f-email" value={f.email} onChange={set("email")} /></Field>
          <Field label={<><Phone className="size-3.5" aria-hidden />Điện thoại</>} htmlFor="f-phone"><Input id="f-phone" value={f.phone} onChange={set("phone")} /></Field>
        </div>
        <Field label="Liên kết" htmlFor="f-url" hint="Nhiều giá trị cách nhau bằng dấu phẩy"><Input id="f-url" value={f.url} onChange={set("url")} /></Field>
        <Field label={<>Số năm kinh nghiệm {edited("experience_years")}</>} htmlFor="f-years">
          <Input id="f-years" type="number" step={0.1} min={0} value={f.years} onChange={set("years")} className="w-32" />
        </Field>
        <Field label={<><Tags className="size-3.5" aria-hidden />Kỹ năng {edited("skills")}</>} htmlFor="f-skill">
          <div className="flex flex-wrap gap-1.5">
            {skills.map((s) => (
              <span key={s} className="inline-flex items-center gap-1 rounded-md border bg-muted py-0.5 pl-2 pr-1 text-sm">
                {s}
                <button onClick={() => setSkills(skills.filter((x) => x !== s))} aria-label={`Bỏ kỹ năng ${s}`}
                  className="cursor-pointer rounded p-0.5 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"><X className="size-3.5" /></button>
              </span>
            ))}
            {!skills.length && <span className="text-sm text-muted-foreground">Chưa có kỹ năng</span>}
          </div>
          <Input id="f-skill" value={skill} onChange={(e) => setSkill(e.target.value)} placeholder="Thêm kỹ năng rồi nhấn Enter"
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); addSkill(); } }} />
        </Field>
        <Field label="Ghi chú của HR" htmlFor="f-note"><Input id="f-note" value={f.note} onChange={set("note")} /></Field>
        <div className="flex flex-wrap gap-2 border-t pt-4">
          <Button onClick={save}><Save />Lưu thay đổi</Button>
          <Button variant="outline" onClick={() => onSave({ verified: !d.verified }, d.verified ? "Đã bỏ đánh dấu" : "Đã đánh dấu kiểm tra")}>
            <BadgeCheck />{d.verified ? "Bỏ đánh dấu" : "Đánh dấu đã kiểm tra"}
          </Button>
          {Object.keys(d.edits || {}).length > 0 && <Button variant="ghost" onClick={onReset}><RotateCcw />Khôi phục kết quả máy</Button>}
        </div>
      </div>
    </Card>
  );
}

function Extraction({ d }: { d: CvDetail }) {
  const [tab, setTab] = useState<"text" | "entities" | "json">("text");
  const ents = useMemo(() => {
    const out: Record<string, string[]> = {};
    for (const sec of d.record.sections || [])
      for (const [t, vals] of Object.entries(sec.entities || {}))
        for (const v of vals) if (!(out[t] ||= []).includes(v)) out[t].push(v);
    return out;
  }, [d]);
  const TABS = [["text", "Theo section", FileText], ["entities", "Thực thể", Tags], ["json", "JSON", Braces]] as const;
  const t = d.record.timings_sec;

  return (
    <Card className="flex min-h-0 flex-col">
      <div className="flex items-center gap-1 border-b px-2" role="tablist" aria-label="Kết quả trích xuất">
        {TABS.map(([k, label, Icon]) => (
          <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}
            className={cn("-mb-px flex h-11 cursor-pointer items-center gap-2 whitespace-nowrap border-b-2 px-3 text-sm font-medium transition-colors duration-150",
              tab === k ? "border-primary text-primary" : "border-transparent text-muted-foreground hover:text-foreground")}>
            <Icon className="size-4" aria-hidden />{label}
          </button>
        ))}
      </div>
      <div className="max-h-[calc(100vh-260px)] min-h-[300px] overflow-y-auto p-4" role="tabpanel">
        {tab !== "json" && (
          <div className="mb-4 flex flex-wrap gap-1.5 text-xs">
            {Object.entries(TYPE_VI).map(([k, v]) => <mark key={k} data-t={k}>{v}</mark>)}
          </div>
        )}
        {tab === "text" && <Highlighted raw={d.raw} />}
        {tab === "entities" && (
          <dl className="space-y-3">
            {Object.entries(TYPE_VI).filter(([k]) => ents[k]).map(([k, v]) => (
              <div key={k} className="grid gap-2 sm:grid-cols-[140px_1fr]">
                <dt className="text-sm font-medium text-muted-foreground">{v}</dt>
                <dd className="flex flex-wrap gap-1.5 text-sm">{ents[k].map((x) => <mark key={x} data-t={k}>{x}</mark>)}</dd>
              </div>
            ))}
            {!Object.keys(ents).length && <p className="text-sm text-muted-foreground">Không có thực thể.</p>}
          </dl>
        )}
        {tab === "json" && <pre className="whitespace-pre-wrap break-words rounded-md bg-sidebar p-4 font-mono text-xs leading-relaxed text-slate-200">{JSON.stringify(d.record, null, 2)}</pre>}
      </div>
      {t && (
        <div className="border-t px-4 py-2 font-mono text-xs text-muted-foreground">
          Thời gian trích xuất {t.total}s · tách section {t.layout}s · NER {t.ner}s
        </div>
      )}
    </Card>
  );
}

function Highlighted({ raw }: { raw: CvDetail["raw"] }) {
  if (!raw?.text) return <p className="text-sm text-muted-foreground">Không có văn bản.</p>;
  return (
    <div className="space-y-4">
      {raw.sections.map(([s, e, label], i) => {
        const parts: React.ReactNode[] = [];
        let pos = s;
        for (const [a, b, t] of raw.spans.filter(([a, b]) => a >= s && b <= e).sort((x, y) => x[0] - y[0])) {
          if (a < pos) continue;
          parts.push(raw.text.slice(pos, a), <mark key={a} data-t={t} title={TYPE_VI[t] || t}>{raw.text.slice(a, b)}</mark>);
          pos = b;
        }
        parts.push(raw.text.slice(pos, e));
        return (
          <section key={i} className="border-l-2 border-primary/30 pl-3">
            <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-primary">{SECTION_VI[label] || label}</h4>
            <div className="whitespace-pre-wrap text-sm leading-7">{parts}</div>
          </section>
        );
      })}
    </div>
  );
}
