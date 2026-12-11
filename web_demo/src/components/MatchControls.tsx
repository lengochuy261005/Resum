// HR controls shared by the single-CV "So khớp JD" tab and the collection "Tìm ứng viên theo JD" view:
//   WeightEditor  one number per factor, pre-filled from match/match.yaml, rescaled to 100%
//   SkillPicker   JD skills as chips; click cycles normal -> important -> required
//   FactorBars    per-factor score of one CV with its share of the total
import { FACTORS, isSoft, normalizeWeights, skillWeight, type Factor, type JD, type Parts, type Weights } from "@/lib/match";
import { MATCH } from "@/lib/matchData";

export const FACTOR_VI: Record<Factor, string> = {
  skills: "Kỹ năng", semantic: "Nội dung", years: "Số năm KN", title: "Chức danh", degree: "Bằng cấp", language: "Ngoại ngữ",
};
export const pct = (v: number) => `${Math.round(v * 100)}%`;
/** match.yaml defaults as whole percentages (what the inputs show before HR edits them). */
export const defaultPercents = (): Weights =>
  Object.fromEntries(FACTORS.map(k => [k, Math.round((MATCH.weights as Weights)[k] * 100)])) as Weights;

export function WeightEditor({ value, onChange }: { value: Weights; onChange: (w: Weights) => void }) {
  const w = normalizeWeights(value);
  const allZero = FACTORS.every(k => !(value[k] > 0));
  return (
    <div className="grid gap-2">
      <div className="grid grid-cols-3 gap-2">
        {FACTORS.map(k => (
          <label key={k} className="grid gap-0.5 text-xs">
            <span className="flex justify-between text-muted-foreground"><span>{FACTOR_VI[k]}</span><span className="tabular-nums">{pct(w[k])}</span></span>
            <input type="number" min={0} max={100} step={5} value={value[k]} aria-label={`Trọng số ${FACTOR_VI[k]}`}
              onChange={e => onChange({ ...value, [k]: Math.max(0, +e.target.value || 0) })}
              className="h-8 w-full rounded-md border bg-background px-2 text-sm tabular-nums" />
          </label>
        ))}
      </div>
      <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
        <span>{allZero ? "Tất cả bằng 0: dùng lại trọng số mặc định." : "Nhập số bất kỳ, tổng tự quy về 100%."}</span>
        <button type="button" className="rounded border px-2 py-1 hover:bg-muted" onClick={() => onChange(defaultPercents())}>Đặt lại mặc định</button>
      </div>
    </div>
  );
}

type Level = "normal" | "important" | "required";
const levelOf = (jd: JD, s: string): Level => jd.required.includes(s) ? "required" : jd.important.includes(s) ? "important" : "normal";
const CHIP: Record<Level, string> = {
  normal: "border-border bg-background",
  important: "border-amber-500 bg-amber-50 text-amber-900 dark:bg-amber-950 dark:text-amber-100",
  required: "border-red-500 bg-red-50 text-red-900 dark:bg-red-950 dark:text-red-100",
};

/** `jd` already has the HR choices applied; onChange gets the new important / required lists. */
export function SkillPicker({ jd, onChange }: { jd: JD; onChange: (important: string[], required: string[]) => void }) {
  const cycle = (s: string) => {
    const lv = levelOf(jd, s);
    const imp = jd.important.filter(x => x !== s), req = jd.required.filter(x => x !== s);
    if (lv === "normal") imp.push(s); else if (lv === "important") req.push(s);
    onChange(imp, req);
  };
  if (!jd.skills.length) return <span className="text-sm text-muted-foreground">Không nhận ra kỹ năng nào trong JD.</span>;
  return (
    <div className="grid gap-1.5">
      <div className="flex flex-wrap gap-1">
        {jd.skills.map(s => {
          const lv = levelOf(jd, s);
          const note = jd.implied.includes(s) ? "suy từ vị trí" : jd.preferred.includes(s) ? "là lợi thế" : isSoft(s) ? "kỹ năng mềm" : "";
          return (
            <button key={s} type="button" onClick={() => cycle(s)} aria-pressed={lv !== "normal"}
              title={`${lv === "required" ? "Bắt buộc" : lv === "important" ? "Quan trọng" : "Thường"}${note ? ` · ${note}` : ""} · trọng số ×${skillWeight(jd, s)}. Bấm để đổi.`}
              className={`rounded-full border px-2 py-0.5 text-xs transition-colors ${CHIP[lv]} ${lv === "normal" && note ? "border-dashed text-muted-foreground" : ""}`}>
              {lv === "required" ? "● " : lv === "important" ? "★ " : ""}{s}<span className="ml-1 tabular-nums opacity-60">×{skillWeight(jd, s)}</span>
            </button>
          );
        })}
      </div>
      <p className="text-xs leading-relaxed text-muted-foreground">
        Bấm một kỹ năng để đổi: thường → <span className="text-amber-700 dark:text-amber-300">★ quan trọng</span> (×{MATCH.skill_cfg.important_weight}) →
        {" "}<span className="text-red-700 dark:text-red-300">● bắt buộc</span> (×{MATCH.skill_cfg.important_weight}, CV thiếu bị trừ tới {pct(MATCH.skill_cfg.required_penalty)} điểm chung).
        Viền đứt: kỹ năng mềm, "là lợi thế" hoặc suy từ vị trí, tính nhẹ hơn.
      </p>
    </div>
  );
}

export function FactorBars({ parts, weights, semanticLabel }: { parts: Parts; weights: Weights; semanticLabel?: string }) {
  return (
    <div className="grid gap-1">
      {FACTORS.map(k => (
        <div key={k} className={`grid grid-cols-[150px_minmax(0,1fr)_3rem] items-center gap-2 text-xs ${weights[k] ? "" : "opacity-40"}`}>
          <span className="truncate">{k === "semantic" && semanticLabel ? semanticLabel : FACTOR_VI[k]} <span className="tabular-nums text-muted-foreground">· {pct(weights[k])}</span></span>
          <span className="h-2.5 overflow-hidden rounded bg-muted"><span className="block h-full rounded bg-emerald-600" style={{ width: pct(parts[k]) }} /></span>
          <span className="text-right tabular-nums">{pct(parts[k])}</span>
        </div>
      ))}
    </div>
  );
}
