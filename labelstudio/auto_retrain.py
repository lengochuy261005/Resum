"""Export a Label Studio project through its API and retrain the model behind it.
The ML backend starts this in the background after every RETRAIN_EVERY submitted tasks;
it can also be run by hand:

    python labelstudio/auto_retrain.py --project 3 --kind yolo
    python labelstudio/auto_retrain.py --project 5 --kind ner

Needs LABEL_STUDIO_API_KEY (Account & Settings > Personal Access Token / Legacy Token).
yolo: labelstudio/retrain.py -> models/finetune.pt
ner : python -m ner.train (from the pretrained encoder, on every labeled CV) -> models/ner.pt
Both files are replaced only at the end, so the backend keeps serving the old model until then.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import LS_ROUNDS_DIR, LS_URL, NER_WEIGHTS, RUNS_DIR  # noqa: E402


def _request(url: str, headers: dict, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def export_project(project: int, dst: Path) -> int:
    url = os.getenv("LABEL_STUDIO_URL", LS_URL).rstrip("/")
    key = os.getenv("LABEL_STUDIO_API_KEY")
    if not key:
        sys.exit("LABEL_STUDIO_API_KEY chưa đặt (Label Studio > Account & Settings > Access Token)")
    if key.count(".") == 2:  # personal access token (JWT refresh token) -> short-lived access token
        auth = "Bearer " + _request(f"{url}/api/token/refresh", {}, {"refresh": key})["access"]
    else:                    # legacy token
        auth = "Token " + key
    tasks = _request(f"{url}/api/projects/{project}/export?exportType=JSON", {"Authorization": auth})
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    return len(tasks)


def has_ner_labels(task: dict) -> bool:
    """Tasks submitted with only section fixes would teach the model 'no entity here'."""
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return bool(anns) and any(r.get("from_name") == "label" for r in anns[-1]["result"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=int, required=True)
    ap.add_argument("--kind", choices=["yolo", "ner"], required=True)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    export = LS_ROUNDS_DIR / f"{a.kind}_{stamp}" / "export.json"
    print(f"export project {a.project}: {export_project(a.project, export)} task -> {export}", flush=True)

    if a.kind == "yolo":
        cmd = [sys.executable, "labelstudio/retrain.py", "--export", str(export)]
        if a.epochs:
            cmd += ["--epochs", str(a.epochs)]
        subprocess.run(cmd, check=True, cwd=ROOT)
        return

    tasks = [t for t in json.loads(export.read_text(encoding="utf-8")) if has_ner_labels(t)]
    if len(tasks) < 3:
        sys.exit(f"Mới có {len(tasks)} CV có nhãn NER, cần ít nhất 3 để train.")
    export.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    out = RUNS_DIR / "ner" / f"auto_{stamp}"
    cmd = [sys.executable, "-m", "ner.train", "--export", str(export), "--out", str(out),
           "--model", os.getenv("NER_BASE", "vinai/phobert-base-v2")]
    if a.epochs:
        cmd += ["--epochs", str(a.epochs)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    NER_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if NER_WEIGHTS.exists():  # keep the old one for rollback
        shutil.copy2(NER_WEIGHTS, NER_WEIGHTS.with_name(f"ner_before_{stamp}.pt"))
    tmp = NER_WEIGHTS.with_suffix(".tmp")
    shutil.copy2(out / "best.pt", tmp)
    tmp.replace(NER_WEIGHTS)
    print(f"Đã cập nhật {NER_WEIGHTS} ({len(tasks)} CV). ML backend dùng model mới ở request kế tiếp.")


if __name__ == "__main__":
    main()
