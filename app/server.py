"""CV Hub: a small recruitment web app on top of the extraction pipeline.

    python -m app.server                       # http://127.0.0.1:8000
    python -m app.server --port 8000 --device cpu
No login: keep the default host 127.0.0.1, the API serves every stored CV (names, phones, files).

HR uploads CVs (PDF, DOCX or images), the server extracts a structured profile in a background worker
(cvparse.structure.CVExtractor: rules on the document structure, YOLO + OCR for scans, PhoBERT-CRF NER),
stores everything in SQLite, lets HR correct the fields, and ranks the stored candidates against a job
description (match.jd.Matcher). Data lives in outputs/app/ (cvhub.sqlite + uploads/); nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import queue
import sqlite3
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_DIR = Path(os.environ.get("CVHUB_DATA", ROOT / "outputs" / "app"))
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "cvhub.sqlite"
# CVHUB_WEB=_archive/2026-12-08/web_cu/web serves the previous (vanilla JS) front end
WEB_DIR = Path(os.environ.get("CVHUB_WEB", Path(__file__).with_name("web")))
ALLOWED = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
MAX_BYTES = 20 * 1024 * 1024
EDITABLE = ("name", "job_title", "contacts", "skills", "experience_years")

log = logging.getLogger("cvhub")


# ----------------------------------------------------------------------------- storage
class Store:
    """SQLite with one row per uploaded CV. `record` is the extractor output, `edits` holds HR corrections
    (applied on top of the record when read), so re-processing never loses a correction."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()
        with self.conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS cvs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, stored TEXT NOT NULL,
                sha1 TEXT NOT NULL UNIQUE, status TEXT NOT NULL, error TEXT, record TEXT, edits TEXT DEFAULT '{}',
                verified INTEGER DEFAULT 0, note TEXT DEFAULT '', created_at TEXT, updated_at TEXT)""")
            # `raw` (full text + NER spans) lives in its own column so listing CVs never parses it
            if "raw" not in {r[1] for r in c.execute("PRAGMA table_info(cvs)")}:
                c.execute("ALTER TABLE cvs ADD COLUMN raw TEXT")
                for cv_id, record in c.execute("SELECT id, record FROM cvs WHERE record IS NOT NULL").fetchall():
                    rec = json.loads(record)  # one-time move of `raw` out of rows stored before
                    raw = rec.pop("raw", None)
                    c.execute("UPDATE cvs SET record=?, raw=? WHERE id=?", (json.dumps(rec, ensure_ascii=False),
                              json.dumps(raw, ensure_ascii=False) if raw else None, cv_id))

    def conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    def run(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self.lock, self.conn() as c:
            return c.execute(sql, args)

    def all(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self.conn() as c:
            return c.execute(sql, args).fetchall()

    def get(self, cv_id: int) -> sqlite3.Row:
        rows = self.all("SELECT * FROM cvs WHERE id = ?", (cv_id,))
        if not rows:
            raise HTTPException(404, "Không tìm thấy CV")
        return rows[0]

    def version(self) -> str:
        r = self.all("SELECT COUNT(*) n, MAX(updated_at) u FROM cvs WHERE status = 'done'")[0]
        return f"{r['n']}|{r['u']}"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def effective(row: sqlite3.Row) -> dict:
    """Extractor record with HR edits applied; raw spans removed (served separately)."""
    rec = json.loads(row["record"]) if row["record"] else {}
    rec.pop("raw", None)  # rows stored before the `raw` column existed
    edits = json.loads(row["edits"] or "{}")
    for k in EDITABLE:
        if k in edits:
            rec[k] = edits[k]
    return rec


def summary(row: sqlite3.Row) -> dict:
    rec = effective(row)
    contacts = rec.get("contacts", {})
    return {"id": row["id"], "filename": row["filename"], "status": row["status"], "error": row["error"],
            "name": rec.get("name"), "job_title": rec.get("job_title"),
            "email": (contacts.get("email") or [None])[0], "phone": (contacts.get("phone") or [None])[0],
            "skills": rec.get("skills", []), "experience_years": rec.get("experience_years"),
            "layout_source": rec.get("layout_source"), "verified": bool(row["verified"]),
            "edited": row["edits"] not in (None, "", "{}"), "created_at": row["created_at"]}


# ----------------------------------------------------------------------------- background extraction
class Worker:
    """One thread, one model copy: CVs are processed in upload order."""

    def __init__(self, store: Store, device: str | None) -> None:
        self.store, self.device = store, device
        self.q: queue.Queue[int] = queue.Queue()
        self.current: int | None = None
        self._extractor = None
        self.models: dict = {}
        threading.Thread(target=self._loop, daemon=True, name="cvhub-worker").start()

    @property
    def extractor(self):
        if self._extractor is None:
            from config import NER_WEIGHTS, active_weights
            from cvparse.structure import CVExtractor

            def shown(p: Path) -> str:  # relative when inside the project, full path otherwise
                return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
            predictor = None
            if NER_WEIGHTS.exists():
                from ner.predict import NerPredictor
                predictor = NerPredictor(NER_WEIGHTS, device=self.device)
                self.models["ner"] = shown(NER_WEIGHTS)
            else:
                from ner.weak_label import WeakLabeler
                predictor = WeakLabeler()
                self.models["ner"] = f"weak_label (không thấy {NER_WEIGHTS})"
            self.models["yolo"] = shown(active_weights())
            self._extractor = CVExtractor(predictor)
        return self._extractor

    def submit(self, cv_id: int) -> None:
        self.q.put(cv_id)

    def _loop(self) -> None:
        while True:
            cv_id = self.q.get()
            self.current = cv_id
            try:
                row = self.store.get(cv_id)
                self.store.run("UPDATE cvs SET status='processing', updated_at=? WHERE id=?", (now(), cv_id))
                rec = self.extractor.extract(Path(row["stored"]), keep_raw=True)
                rec["cv"] = row["filename"]
                raw = rec.pop("raw")
                if not raw["text"].strip():  # empty file, blank scan or OCR found nothing: say so
                    self.store.run("UPDATE cvs SET status='error', error=?, record=?, raw=?, updated_at=? WHERE id=?",
                                   ("Không đọc được chữ nào (file rỗng, ảnh trắng hoặc OCR không ra chữ)",
                                    json.dumps(rec, ensure_ascii=False), json.dumps(raw, ensure_ascii=False),
                                    now(), cv_id))
                    continue
                self.store.run("UPDATE cvs SET status='done', error=NULL, record=?, raw=?, updated_at=? WHERE id=?",
                               (json.dumps(rec, ensure_ascii=False), json.dumps(raw, ensure_ascii=False),
                                now(), cv_id))
            except HTTPException:
                pass  # deleted while queued
            except Exception as e:  # noqa: BLE001 - one bad file must not stop the queue
                log.exception("extraction failed for %s", cv_id)
                self.store.run("UPDATE cvs SET status='error', error=?, updated_at=? WHERE id=?",
                               (f"{type(e).__name__}: {e}", now(), cv_id))
            finally:
                self.current = None
                self.q.task_done()


# ----------------------------------------------------------------------------- JD matching
class MatchService:
    """match.jd.Matcher over the stored candidates; rebuilt when the set of done CVs changes."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self._key, self._matcher, self._lock = None, None, threading.Lock()

    def matcher(self):
        from match.jd import Matcher
        key = self.store.version()
        with self._lock:
            if key != self._key:
                rows = self.store.all("SELECT * FROM cvs WHERE status='done'")
                recs = []
                for r in rows:
                    rec = effective(r)
                    rec["cv"] = str(r["id"])
                    if r["edits"] and "skills" in json.loads(r["edits"]):
                        # the matcher looks for JD skills in the CV text: expose HR-added skills there too
                        rec["sections"] = rec.get("sections", []) + [
                            {"label": "SKILLS", "text": ", ".join(rec.get("skills", [])), "entities": {}}]
                    recs.append(rec)
                path = DATA_DIR / "match_records.jsonl"
                path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
                emb = self._matcher._emb if self._matcher is not None else None
                self._matcher = Matcher(path, embedder=emb, cache_dir=DATA_DIR / "match_cache")
                self._key = key
            return self._matcher


# ----------------------------------------------------------------------------- API
class Edit(BaseModel):
    name: str | None = None
    job_title: str | None = None
    contacts: dict[str, list[str]] | None = None
    skills: list[str] | None = None
    experience_years: float | None = None
    verified: bool | None = None
    note: str | None = None


class MatchQuery(BaseModel):
    text: str
    top: int = 10
    weights: dict[str, float] | None = None
    important: list[str] | None = None
    required: list[str] | None = None


class RagQuery(BaseModel):
    question: str
    k: int = 5
    use_filters: bool = True


def create_app(device: str | None = None) -> FastAPI:
    store = Store(DB_PATH)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    worker = Worker(store, device)
    matches = MatchService(store)
    # CVs left queued/processing by a previous run go back into the queue
    for r in store.all("SELECT id FROM cvs WHERE status IN ('queued', 'processing') ORDER BY id"):
        store.run("UPDATE cvs SET status='queued' WHERE id=?", (r["id"],))
        worker.submit(r["id"])

    app = FastAPI(title="CV Hub", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/status")
    def status() -> dict:
        counts = {r["status"]: r["n"] for r in store.all("SELECT status, COUNT(*) n FROM cvs GROUP BY status")}
        return {"counts": counts, "queue": worker.q.qsize(), "current": worker.current, "models": worker.models,
                "device": device or "auto"}

    @app.post("/api/cvs")
    async def upload(files: list[UploadFile] = File(...)) -> list[dict]:
        out = []
        for f in files:
            name = Path(f.filename or "cv").name
            ext = Path(name).suffix.lower()
            if ext not in ALLOWED:
                out.append({"filename": name, "error": f"Định dạng {ext or '?'} không được hỗ trợ"})
                continue
            data = await f.read()
            if not data or len(data) > MAX_BYTES:
                out.append({"filename": name, "error": "Tệp rỗng hoặc lớn hơn 20 MB"})
                continue
            sha = hashlib.sha1(data).hexdigest()
            dup = store.all("SELECT id, status FROM cvs WHERE sha1=?", (sha,))
            if dup:
                out.append({"filename": name, "id": dup[0]["id"], "status": dup[0]["status"], "duplicate": True})
                continue
            cur = store.run("INSERT INTO cvs (filename, stored, sha1, status, created_at, updated_at) "
                            "VALUES (?, '', ?, 'queued', ?, ?)", (name, sha, now(), now()))
            cv_id = cur.lastrowid
            stored = UPLOAD_DIR / f"{cv_id:05d}_{sha[:8]}{ext}"
            stored.write_bytes(data)
            store.run("UPDATE cvs SET stored=? WHERE id=?", (str(stored), cv_id))
            worker.submit(cv_id)
            out.append({"filename": name, "id": cv_id, "status": "queued", "duplicate": False})
        return out

    @app.get("/api/cvs")
    def list_cvs(q: str = "", skill: str = "", min_years: float = 0, status: str = "") -> list[dict]:
        rows = [summary(r) for r in store.all("SELECT id, filename, status, error, record, edits, verified, "
                                              "created_at FROM cvs ORDER BY id DESC")]
        ql, sl = q.lower().strip(), skill.lower().strip()

        def keep(s: dict) -> bool:
            hay = " ".join(str(s.get(k) or "") for k in ("name", "job_title", "email", "phone", "filename")).lower()
            hay += " " + " ".join(s["skills"]).lower()
            return ((not ql or ql in hay) and (not sl or any(sl in x.lower() for x in s["skills"]))
                    and (s["experience_years"] or 0) >= min_years and (not status or s["status"] == status))
        return [s for s in rows if keep(s)]

    @app.get("/api/cvs/{cv_id}")
    def get_cv(cv_id: int) -> dict:
        row = store.get(cv_id)
        rec = json.loads(row["record"]) if row["record"] else {}
        raw = json.loads(row["raw"]) if row["raw"] else rec.get("raw")
        return {**summary(row), "record": effective(row), "raw": raw,
                "edits": json.loads(row["edits"] or "{}"), "note": row["note"],
                "extracted": {k: rec.get(k) for k in EDITABLE}}

    @app.patch("/api/cvs/{cv_id}")
    def edit_cv(cv_id: int, body: Edit) -> dict:
        row = store.get(cv_id)
        edits = json.loads(row["edits"] or "{}")
        for k in EDITABLE:
            v = getattr(body, k)
            if v is not None:
                edits[k] = v
        verified = row["verified"] if body.verified is None else int(body.verified)
        note = row["note"] if body.note is None else body.note
        store.run("UPDATE cvs SET edits=?, verified=?, note=?, updated_at=? WHERE id=?",
                  (json.dumps(edits, ensure_ascii=False), verified, note, now(), cv_id))
        return get_cv(cv_id)

    @app.post("/api/cvs/{cv_id}/reset")
    def reset_edits(cv_id: int) -> dict:
        store.get(cv_id)
        store.run("UPDATE cvs SET edits='{}', updated_at=? WHERE id=?", (now(), cv_id))
        return get_cv(cv_id)

    @app.post("/api/cvs/{cv_id}/reprocess")
    def reprocess(cv_id: int) -> dict:
        store.get(cv_id)
        store.run("UPDATE cvs SET status='queued', updated_at=? WHERE id=?", (now(), cv_id))
        worker.submit(cv_id)
        return {"id": cv_id, "status": "queued"}

    @app.delete("/api/cvs/{cv_id}")
    def delete_cv(cv_id: int) -> dict:
        row = store.get(cv_id)
        store.run("DELETE FROM cvs WHERE id=?", (cv_id,))
        Path(row["stored"]).unlink(missing_ok=True)
        return {"deleted": cv_id}

    @app.get("/api/cvs/{cv_id}/file")
    def get_file(cv_id: int) -> FileResponse:
        row = store.get(cv_id)
        return FileResponse(row["stored"], filename=row["filename"])

    @app.get("/api/jd-samples")
    def jd_samples() -> list[dict]:
        return [{"name": p.stem, "text": p.read_text(encoding="utf-8")}
                for p in sorted((ROOT / "data" / "external" / "jd_samples").glob("*.txt"))]

    @app.post("/api/match")
    def match(body: MatchQuery) -> dict:
        if not body.text.strip():
            raise HTTPException(400, "JD trống")
        if not store.all("SELECT 1 FROM cvs WHERE status='done' LIMIT 1"):
            raise HTTPException(400, "Chưa có CV nào được xử lý xong")
        from match.jd import FACTORS, explain, normalize_weights
        m = matches.matcher()
        hr = {}
        if body.weights:
            try:
                hr["weights"] = normalize_weights({k: body.weights.get(k, 0) for k in FACTORS})
            except ValueError as e:
                raise HTTPException(400, "Cần ít nhất một trọng số lớn hơn 0") from e
        if body.important:
            hr["important"] = body.important
        if body.required:
            hr["required"] = body.required
        t = time.perf_counter()
        jd, top = m.run("jd", body.text, max(1, min(body.top, 100)), **hr)
        rows = {str(r["id"]): r for r in store.all("SELECT * FROM cvs WHERE status='done'")}
        res = []
        for x in top:
            s = summary(rows[x.cv]) if x.cv in rows else {"id": int(x.cv)}
            res.append({**s, "score": x.score, "parts": x.parts, "matched": x.matched, "missing": x.missing,
                        "missing_required": x.missing_required, "explain": explain(x, jd)})
        return {"jd": {"title": jd.title, "skills": jd.skills, "min_years": jd.min_years, "degree_level": jd.degree_level,
                       "languages": jd.languages, "position": jd.position, "required": jd.required,
                       "important": jd.important},
                "results": res, "seconds": round(time.perf_counter() - t, 2)}

    rag_index: list = []  # loaded on first question (outputs/rag, built by `python -m rag.rag --build`)

    @app.post("/api/rag")
    def rag(body: RagQuery) -> dict:
        if not body.question.strip():
            raise HTTPException(400, "Câu hỏi trống")
        from rag.rag import OUT_DIR, CVIndex, answer
        if not rag_index:
            if not (OUT_DIR / "chunks.jsonl").exists():
                raise HTTPException(400, "Chưa có chỉ mục RAG: chạy python -m rag.rag --build")
            emb = matches._matcher._emb if matches._matcher is not None else None  # reuse the loaded E5 model
            rag_index.append(CVIndex.load(OUT_DIR, embedder=emb))
        t = time.perf_counter()
        res = answer(rag_index[0], body.question, max(1, min(body.k, 20)), body.use_filters)
        return {**res, "seconds": round(time.perf_counter() - t, 2)}

    @app.get("/api/export")
    def export(format: str = "csv") -> Response:
        rows = store.all("SELECT * FROM cvs WHERE status='done' ORDER BY id")
        if format == "jsonl":
            body = "".join(json.dumps({"id": r["id"], **effective(r)}, ensure_ascii=False) + "\n" for r in rows)
            return Response(body, media_type="application/x-ndjson",
                            headers={"Content-Disposition": "attachment; filename=cvhub.jsonl"})
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "tệp", "họ tên", "vị trí", "email", "điện thoại", "số năm kinh nghiệm", "kỹ năng", "đã kiểm tra"])
        for r in rows:
            s = summary(r)
            w.writerow([s["id"], s["filename"], s["name"], s["job_title"], s["email"], s["phone"],
                        s["experience_years"], "; ".join(s["skills"]), "có" if s["verified"] else ""])
        return Response("﻿" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=cvhub.csv"})

    return app


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", help="cpu or cuda for the NER model (default: cuda if available)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(args.device), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
