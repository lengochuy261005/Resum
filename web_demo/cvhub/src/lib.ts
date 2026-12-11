// API client, shared types and Vietnamese labels for the CV Hub front end (talks to app/server.py).
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export const cn = (...c: ClassValue[]) => twMerge(clsx(c));

export async function api<T>(path: string, opts: RequestInit = {}): Promise<T> {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const d = (await res.json()).detail;
      msg = typeof d === "string" ? d : JSON.stringify(d);
    } catch { /* not json */ }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json();
}

export const post = (body: unknown, method = "POST"): RequestInit =>
  ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const splitList = (s: string) => s.split(",").map((x) => x.trim()).filter(Boolean);

export type Status = "done" | "queued" | "processing" | "error";

export interface CvSummary {
  id: number; filename: string; status: Status; error: string | null;
  name: string | null; job_title: string | null; email: string | null; phone: string | null;
  skills: string[]; experience_years: number | null; layout_source: string | null;
  verified: boolean; edited: boolean; created_at: string;
}

export interface CvRecord {
  name?: string; job_title?: string; contacts?: Record<string, string[]>; skills?: string[];
  experience_years?: number; layout_source?: string;
  sections?: { label: string; text: string; entities?: Record<string, string[]> }[];
  timings_sec?: { total: number; layout: number; ner: number };
}

export interface CvDetail extends CvSummary {
  record: CvRecord; edits: Record<string, unknown>; note: string;
  raw: { text: string; sections: [number, number, string][]; spans: [number, number, string][] } | null;
}

export interface ServerStatus {
  counts: Partial<Record<Status, number>>; queue: number; current: number | null;
  models: { ner?: string; yolo?: string }; device: string;
}

export interface MatchRow extends CvSummary {
  score: number; parts: Record<string, number>; matched: string[]; missing: string[];
  missing_required: string[]; explain: string;
}

export interface MatchResponse {
  jd: { title: string; skills: string[]; min_years: number; degree_level: number | null; languages: string[];
        position: string | null; required: string[]; important: string[] };
  results: MatchRow[]; seconds: number;
}

export interface RagResponse {
  question: string; mode: string; filters: Record<string, string>; answer: string; seconds: number;
  sources: { cv: string; section: string; name: string; text: string; score: number }[];
}

export const TYPE_VI: Record<string, string> = {
  PERSON: "Họ tên", ADDRESS: "Địa chỉ", JOB_TITLE: "Vị trí", ORG: "Công ty/Tổ chức", SCHOOL: "Trường",
  DEGREE: "Bằng cấp", MAJOR: "Chuyên ngành", SKILL: "Kỹ năng", CERT: "Chứng chỉ",
};
export const SECTION_VI: Record<string, string> = {
  NAME: "Họ tên", JOB_TITLE: "Vị trí ứng tuyển", CONTACT: "Liên hệ", SUMMARY: "Giới thiệu", EDUCATION: "Học vấn",
  EXPERIENCE: "Kinh nghiệm", SKILLS: "Kỹ năng", ACHIEVEMENT: "Thành tích / hoạt động", OTHER: "Khác",
  CERTIFICATION: "Chứng chỉ", PROJECT: "Dự án", LANGUAGE: "Ngoại ngữ", REFERENCE: "Người tham chiếu",
  HEADER: "Phần đầu CV",
};
export const STATUS_VI: Record<Status, string> = { done: "Đã xử lý", queued: "Đang chờ", processing: "Đang xử lý", error: "Lỗi" };
export const FACTORS: [string, string, number][] = [["skills", "Kỹ năng", 35], ["semantic", "Ngữ nghĩa (E5)", 25],
  ["years", "Số năm KN", 15], ["title", "Vị trí", 10], ["degree", "Bằng cấp", 10], ["language", "Ngoại ngữ", 5]];

export const initials = (s: string | null | undefined) =>
  (s || "?").trim().split(/\s+/).slice(-2).map((w) => w[0]).join("").toUpperCase();
