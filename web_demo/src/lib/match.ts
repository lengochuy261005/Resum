// CV <-> JD matching in the browser: TypeScript port of match/jd.py.
// The JD is plain text (no YOLO). Six factors in [0, 1], weighted by HR (defaults from match/match.yaml):
//   skills    weighted share of JD skills found in the CV; important / required x3, soft and "is a plus" x0.5,
//             a missing REQUIRED skill also scales the total down
//   semantic  cosine of word / word-pair counts between JD and CV profile
//             (ponytail: lexical; the Python matcher uses multilingual-E5, shipped precomputed for the sample JDs)
//   years     min(1, cv years / JD minimum)        title     taxonomy position / industry, else word-pair overlap
//   degree    1 if CV degree >= required, 0.5 one level below, else 0
//   language  share of the JD's foreign languages found in the CV
import { findFields, type Section } from "./cvparse";
import { MATCH } from "./matchData";
import { COLLECTION } from "./collectionData";

export type Factor = "skills" | "semantic" | "years" | "title" | "degree" | "language";
export const FACTORS = MATCH.factors as readonly Factor[];
export type Weights = Record<Factor, number>;
export type Parts = Record<Factor, number>;
export interface JD {
  title: string; skills: string[]; minYears: number; degreeLevel: number; languages: string[];
  position: string; industry: string; important: string[]; required: string[]; preferred: string[]; implied: string[];
  weights: Partial<Weights> | null;
}
/** HR input; undefined keeps what the JD text says. */
export interface HR { weights?: Partial<Weights>; important?: string[]; required?: string[] }
export interface MatchResult {
  jd: JD; score: number; parts: Parts; weights: Weights; matched: string[]; missing: string[]; missingRequired: string[];
  languages: string[]; cvYears: number; cvDegree: number; cvPosition: string;
}

const norm = (s: string) => s.normalize("NFC").toLowerCase().split(/\s+/).filter(Boolean).join(" ");
const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const bounded = (forms: readonly string[]) =>
  `(?<![\\p{L}\\p{N}_#+])(?:${[...forms].sort((a, b) => b.length - a.length).map(esc).join("|")})(?![\\p{L}\\p{N}_#+])`;
const SKILL_SRC: [string, string][] = Object.entries(MATCH.skills as Record<string, readonly string[]>).map(([c, f]) => [c, bounded(f)]);
const SKILL_RE = new Map(SKILL_SRC.map(([c, src]) => [c, new RegExp(src, "u")]));
const LANGS = new Set<string>(MATCH.languages), SOFT = new Set<string>(MATCH.soft);
const CANON = new Map([...SKILL_RE.keys()].map(c => [norm(c), c]));
const TITLE_RE = MATCH.positions.flatMap((p, i) => p.titles.map(kw => ({ p, i, kw, rx: new RegExp(bounded([kw]), "u") })));
const PROFILE = ["JOB_TITLE", "SUMMARY", "EXPERIENCE", "SKILLS", "EDUCATION"];

export const hasSkill = (canon: string, textLower: string) => SKILL_RE.get(canon)?.test(textLower) ?? false;
export const isSoft = (canon: string) => SOFT.has(canon);

/** Canonical skills in the text; a hit that only occurs inside a longer hit is dropped ("SEO" in "viết bài chuẩn SEO"). */
export function findSkills(text: string): string[] {
  const t = norm(text);
  const spans: [number, number, string][] = [];
  for (const [c, src] of SKILL_SRC) for (const m of t.matchAll(new RegExp(src, "gu"))) spans.push([m.index, m.index + m[0].length, c]);
  const keep = new Set<string>();
  for (const [a, b, c] of spans)
    if (!spans.some(([x, y, o]) => o !== c && x <= a && b <= y && y - x > b - a)) keep.add(c);
  return [...keep].sort();
}

/** HR-typed names -> canonical skills (exact name first, then alias lookup). */
export function resolveSkills(names: string[]): string[] {
  const out: string[] = [];
  for (const n of names) for (const h of CANON.has(norm(n)) ? [CANON.get(norm(n))!] : findSkills(n)) if (!out.includes(h)) out.push(h);
  return out;
}

/** Position named in a title: its own name first, else the longest title keyword (file order breaks ties). */
export function positionFor(title: string): (typeof MATCH.positions)[number] | null {
  const t = norm(title);
  let best: { named: boolean; len: number; i: number; p: (typeof MATCH.positions)[number] } | null = null;
  for (const { p, i, kw, rx } of TITLE_RE) {
    if (!rx.test(t)) continue;
    const c = { named: t.includes(norm(p.name)), len: kw.length, i, p };
    if (!best || +c.named > +best.named || (c.named === best.named && (c.len > best.len || (c.len === best.len && c.i < best.i)))) best = c;
  }
  return best?.p ?? null;
}

export function degreeLevel(text: string, lowest = false): number {
  const t = norm(text);
  const found = Object.entries(MATCH.degree_levels).filter(([, kws]) => kws.some(k => t.includes(k))).map(([lv]) => +lv);
  return found.length ? (lowest ? Math.min(...found) : Math.max(...found)) : 0;
}

export function minYears(text: string): number {
  const t = norm(text);
  const vals: number[] = [];
  for (const p of MATCH.years_patterns)
    for (const m of t.matchAll(new RegExp(p, "gu"))) vals.push(parseFloat(m[1].replace(",", ".")));
  const ok = vals.filter(v => v > 0 && v <= 30);
  return ok.length ? Math.min(...ok) : 0;
}

export function parseWeights(s: string): Partial<Weights> {
  const out: Partial<Weights> = {};
  for (const part of s.split(/[,;]/)) {
    const [k, v] = part.split("=").map(x => x.trim());
    if ((FACTORS as readonly string[]).includes(k) && isFinite(+v)) out[k as Factor] = +v;
  }
  return out;
}

/** Missing factors count 0, negatives are clipped, the rest is rescaled to sum to 1 (defaults when all are 0). */
export function normalizeWeights(w: Partial<Weights>): Weights {
  const clip = (k: Factor) => Math.max(+(w[k] ?? 0) || 0, 0);
  const total = FACTORS.reduce((a, k) => a + clip(k), 0);
  if (total <= 0) return { ...(MATCH.weights as Weights) };
  return Object.fromEntries(FACTORS.map(k => [k, clip(k) / total])) as Weights;
}

export function parseJD(text: string): JD {
  const raw = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  const lines = raw.filter(l => !l.startsWith("#"));
  const directive: Record<string, string> = {};
  for (const l of raw) { const m = l.match(/^#\s*(weights|important|required)\s*:\s*(.+)/i); if (m) directive[m[1].toLowerCase()] = m[2]; }
  const body = lines.join("\n"), sk = MATCH.skill_cfg;
  const found = findSkills(body);
  const languages = found.filter(s => LANGS.has(s));
  const skills = found.filter(s => !LANGS.has(s));
  // clause level: "Photoshop, Figma; After Effects is a plus" marks After Effects only
  const clauses = lines.flatMap(l => l.split(/[;.]\s/));
  const onLines = (patterns: readonly string[]) => {
    const hit = new Set(clauses.filter(c => patterns.some(p => norm(c).includes(p))).flatMap(findSkills));
    return skills.filter(s => hit.has(s));
  };
  const required = onLines(sk.required_patterns);
  const preferred = onLines(sk.preferred_patterns).filter(s => !required.includes(s));
  const typed = (key: string) => resolveSkills((directive[key] ?? "").split(/[,;]/).filter(x => x.trim())).filter(s => !LANGS.has(s));
  const important = typed("important");
  for (const s of typed("required")) if (!required.includes(s)) required.push(s);
  for (const s of [...important, ...required]) if (!skills.includes(s)) skills.push(s);   // HR may add a skill the text lacks

  const title = lines[0] ?? "JD";
  const pos = positionFor(title);
  const implied = pos && skills.filter(s => !SOFT.has(s)).length < sk.min_jd_skills
    ? pos.skills.filter(s => !skills.includes(s) && !LANGS.has(s)) : [];
  // degree requirement only from requirement-looking lines, not from the company blurb
  const req = lines.filter(l => /tốt nghiệp|bằng|degree|bachelor|master|cử nhân|thạc sĩ/i.test(l)).join("\n");
  return {
    title, skills: [...skills, ...implied], minYears: minYears(body), degreeLevel: degreeLevel(req, true), languages,
    position: pos?.name ?? "", industry: pos?.industry ?? "", important, required, preferred, implied,
    weights: directive.weights ? parseWeights(directive.weights) : null,
  };
}

/** JD with the HR choices applied (important / required lists replace the ones read from the text). */
export function withHR(jd: JD, hr: HR = {}): JD {
  const important = hr.important ? resolveSkills(hr.important) : jd.important;
  const required = hr.required ? resolveSkills(hr.required) : jd.required;
  return { ...jd, important, required, skills: [...jd.skills, ...[...important, ...required].filter(s => !jd.skills.includes(s))] };
}

export function skillWeight(jd: JD, s: string): number {
  const sk = MATCH.skill_cfg;
  if (jd.important.includes(s) || jd.required.includes(s)) return sk.important_weight;
  if (jd.implied.includes(s)) return sk.implied_weight;
  if (jd.preferred.includes(s)) return sk.preferred_weight;
  return SOFT.has(s) ? sk.soft_weight : 1;
}

const TITLE_STOP = new Set<string>(MATCH.title_cfg.stop);
function titleTerms(title: string): Set<string> {
  const w = norm(title).match(/\p{L}+/gu) ?? [];
  const t = new Set<string>();
  for (let i = 0; i + 1 < w.length; i++) t.add(`${w[i]} ${w[i + 1]}`);
  // eslint-disable-next-line no-control-regex
  for (const x of w) if (x.length >= 5 && /^[\x00-\x7f]+$/.test(x)) t.add(x);
  for (const s of TITLE_STOP) t.delete(s);
  return t;
}
export function titleScore(jd: JD, cvTitle: string, cvPosition: string, cvIndustry: string): number {
  if (!cvTitle.trim()) return 0;
  if (jd.position && jd.position === cvPosition) return 1;
  const a = titleTerms(jd.title), b = titleTerms(cvTitle);
  const overlap = a.size ? [...a].filter(x => b.has(x)).length / a.size : 0;
  return Math.max(overlap, jd.industry && jd.industry === cvIndustry ? MATCH.title_cfg.same_industry : 0);
}

interface CvFacts { full: string; years: number; degree: number; title: string; position: string; industry: string }
function scoreCV(jd: JD, w: Weights, cv: CvFacts, semantic: number) {
  const matched = jd.skills.filter(k => hasSkill(k, cv.full));
  const missingRequired = jd.required.filter(k => !matched.includes(k));
  const languages = jd.languages.filter(k => hasSkill(k, cv.full));
  const total = jd.skills.reduce((a, s) => a + skillWeight(jd, s), 0);
  const gap = jd.degreeLevel - cv.degree;
  const parts: Parts = {
    skills: total ? matched.reduce((a, s) => a + skillWeight(jd, s), 0) / total : 0,
    semantic,
    years: jd.minYears ? Math.min(1, cv.years / jd.minYears) : 1,
    title: titleScore(jd, cv.title, cv.position, cv.industry),
    degree: jd.degreeLevel === 0 || gap <= 0 ? 1 : gap === 1 ? 0.5 : 0,
    language: jd.languages.length ? languages.length / jd.languages.length : 1,
  };
  let score = FACTORS.reduce((a, k) => a + w[k] * parts[k], 0);
  if (jd.required.length) score *= 1 - MATCH.skill_cfg.required_penalty * missingRequired.length / jd.required.length;
  return { score, parts, matched, missing: jd.skills.filter(k => !matched.includes(k)), missingRequired, languages };
}

// ---- CV years of experience (cvparse/structure.py parse_range + total_years)
const now = new Date();
function month(side: string): number | null {
  if (/nay|hiện|present|now/i.test(side)) return now.getFullYear() * 12 + now.getMonth();
  const my = side.match(/(\d{1,2})\s*(?:\/|năm)\s*((?:19|20)\d{2})/);
  if (my) return +my[2] * 12 + Math.min(Math.max(+my[1], 1), 12) - 1;
  const y = side.match(/(?:19|20)\d{2}/);
  return y ? +y[0] * 12 : null;
}
function parseRange(s: string): [number, number] | null {
  const sides = s.split(/\s*[-–—~]\s*/);
  if (sides.length < 2) return null;
  const b = month(sides.slice(1).join("-"));
  const a = b !== null && /^\s*\d{1,2}\s*$/.test(sides[0])
    ? Math.floor(b / 12) * 12 + Math.min(Math.max(+sides[0], 1), 12) - 1 : month(sides[0]);
  return a !== null && b !== null && a <= b ? [a, b] : null;
}
export function experienceYears(sections: Section[]): number {
  const ranges = sections.filter(s => s.label === "EXPERIENCE")
    // "Tháng 8/2024 đến nay" -> "Tháng 8/2024 - nay" so the DATE regex sees a range
    .flatMap(s => findFields(s.text.replace(/\s+(?:đến|tới|to|until)\s+/gi, " - "))
      .filter(f => f[0] === "DATE").map(f => parseRange(f[3])))
    .filter((r): r is [number, number] => r !== null).sort((x, y) => x[0] - y[0]);
  let months = 0, end: number | null = null;
  for (const [a, b] of ranges) {  // overlapping jobs are counted once
    if (end === null || a > end) { months += b - a; end = b; } else if (b > end) { months += b - end; end = b; }
  }
  return Math.round(months / 12 * 10) / 10;
}

// ---- lexical similarity
function bag(text: string): Map<string, number> {
  const w = norm(text).match(/[\p{L}\p{N}#+.]+/gu) ?? [];
  const m = new Map<string, number>();
  for (let i = 0; i < w.length; i++) {
    m.set(w[i], (m.get(w[i]) ?? 0) + 1);
    if (i + 1 < w.length) m.set(`${w[i]} ${w[i + 1]}`, (m.get(`${w[i]} ${w[i + 1]}`) ?? 0) + 1);
  }
  return m;
}
function cosine(a: Map<string, number>, b: Map<string, number>): number {
  let dot = 0, na = 0, nb = 0;
  for (const [k, v] of a) { na += v * v; dot += v * (b.get(k) ?? 0); }
  for (const v of b.values()) nb += v * v;
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

/** One CV (the sections on screen) against a JD. */
export function matchCV(sections: Section[], jdText: string, hr: HR = {}): MatchResult {
  const base = parseJD(jdText), jd = withHR(base, hr);
  const weights = normalizeWeights(hr.weights ?? base.weights ?? MATCH.weights);
  const full = norm(sections.map(s => s.text).join("\n"));
  const profile = sections.filter(s => PROFILE.includes(s.label)).map(s => s.text).join("\n");
  const title = sections.find(s => s.label === "JOB_TITLE")?.text.split("\n")[0] ?? "";
  // header title, else the first line of the first job in EXPERIENCE
  const pos = positionFor(title) ?? positionFor(sections.find(s => s.label === "EXPERIENCE")?.text.split("\n")[0] ?? "");
  const cv: CvFacts = {
    full, years: experienceYears(sections), title: title || (pos ? pos.name : ""), position: pos?.name ?? "", industry: pos?.industry ?? "",
    degree: degreeLevel(sections.filter(s => s.label === "EDUCATION").map(s => s.text).join("\n") || full),
  };
  const r = scoreCV(jd, weights, cv, cosine(bag(jdText), bag(profile || full)));
  return { jd, weights, ...r, cvYears: cv.years, cvDegree: cv.degree, cvPosition: cv.position };
}

// ---- rank the whole CV collection against a JD (match/jd.py Matcher.rank)
// CV fields (skills, years, degree, position) come precomputed from match.jd.load_profiles. The semantic factor is
// the E5 value shipped for the sample JDs (`e5`), else the lexical cosine above min-max scaled over the pool.

export interface RankedCV {
  cv: string; file: string; name: string; jobTitle: string; position: string; score: number; parts: Parts;
  matched: string[]; missing: string[]; missingRequired: string[]; languages: string[]; years: number; degree: number; dupOf: string;
}
type Meta = (typeof COLLECTION.cvs)[number];
type Pool = { meta: Meta; full: string; profile: Map<string, number> }[];
const PROFILE_SECS = ["JOB_TITLE", "SUMMARY", "EXPERIENCE", "SKILLS", "PROJECT", "EDUCATION", "CERTIFICATION"];
let pool: Pool | null = null;
function getPool(): Pool {
  if (pool) return pool;
  const byCv = new Map<string, [string, string][]>();
  for (const [cv, sec, , text] of COLLECTION.chunks) (byCv.get(cv) ?? byCv.set(cv, []).get(cv)!).push([sec, text]);
  pool = COLLECTION.cvs.map(meta => {
    const secs = byCv.get(meta.cv) ?? [];
    const prof = [meta.job_title, "Kỹ năng: " + meta.skills.join(", "),
      ...PROFILE_SECS.flatMap(l => secs.filter(([s]) => s === l).map(([, t]) => t))].filter(p => p.trim());
    return { meta, full: norm(secs.map(([, t]) => t).join("\n")), profile: bag(prof.join("\n")) };
  });
  return pool;
}

export function rankCollection(jdText: string, top = 20, hr: HR = {}, e5?: Record<string, number>):
  { jd: JD; weights: Weights; results: RankedCV[] } {
  const base = parseJD(jdText), jd = withHR(base, hr), q = bag(jdText);
  const weights = normalizeWeights(hr.weights ?? base.weights ?? MATCH.weights);
  const P = getPool();
  let sem: number[];
  if (e5) sem = P.map(c => e5[c.meta.cv] ?? 0);
  else {
    const cos = P.map(c => cosine(q, c.profile));
    const lo = Math.min(...cos), span = Math.max(Math.max(...cos) - lo, 1e-9);
    sem = cos.map(v => (v - lo) / span);
  }
  const results = P.map((c, i): RankedCV => {
    const m = c.meta;
    const r = scoreCV(jd, weights, { full: c.full, years: m.years, degree: m.degree, title: m.job_title, position: m.position, industry: m.industry }, sem[i]);
    return { cv: m.cv, file: m.file, name: m.name, jobTitle: m.job_title, position: m.position, years: m.years, degree: m.degree, dupOf: m.dup_of, ...r };
  });
  // ties: fewer missing required skills, skills factor, title factor, CV years, CV id (same as match/jd.py)
  results.sort((a, b) => b.score - a.score || a.missingRequired.length - b.missingRequired.length || b.parts.skills - a.parts.skills
    || b.parts.title - a.parts.title || b.years - a.years || a.cv.localeCompare(b.cv, undefined, { numeric: true }));
  return { jd, weights, results: results.slice(0, top) };
}
