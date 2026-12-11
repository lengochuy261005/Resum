"""Layout experiments on the text layer: rules vs learned line classifiers vs YOLO, line-level.

Methods (all scored on the same PDF lines, see training/layout_lines.py):
  rules            cvparse.pdf_layout.SectionParser (current default pipeline)
  rules+smooth     rules + sequence smoothing (short run sandwiched between one label)
  yolo             YOLO boxes predicted on the page image, projected onto the PDF lines
  logreg/mlp/gru   line classifiers trained on the train split
     *_gt          targets = YOLO-GT line labels;   *_weak = targets = rule labels only
     *+rule        rule label used as an input feature;  *-rule = without it
  hybrid           rule label, replaced by the classifier when its probability >= tau (tau on val)

Metrics: line accuracy, word accuracy (each GT word vs. the label of its line), per-class
P/R/F1 and macro-F1 over classes with GT support, 95% bootstrap CIs over CVs, paired bootstrap
difference vs rules. Hyper-parameters (tau, smoothing k) are chosen on val only.

    python -m training.line_classifier                       # -> outputs/layout_experiments/<date>/
    python -m training.line_classifier --no-yolo --seeds 42
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn

from config import merge_label
from training.layout_lines import DATASET_DIR, L2I, LABELS, ROOT, Doc, assign_words, doc_features, load_split

NONE = "NONE"


# ----------------------------------------------------------------------------- metrics
def scored(docs: list[Doc], preds: dict[str, list[str]]):
    """[(cv, gt, pred, gt_words)] over lines with a GT label."""
    rows = []
    for d in docs:
        for ln, p in zip(d.lines, preds[d.cv]):
            if ln.gt is not None:
                rows.append((d.cv, ln.gt, p, ln.gt_words))
    return rows


def metrics(rows, classes=None) -> dict:
    classes = classes or sorted({g for _, g, _, _ in rows}, key=L2I.get)
    tp = {c: 0 for c in classes}
    fp, fn = dict(tp), dict(tp)
    ok = words = wok = 0
    for _, g, p, gw in rows:
        ok += g == p
        words += len(gw)
        wok += sum(x == p for x in gw)
        if g == p:
            tp[g] = tp.get(g, 0) + 1
        else:
            if g in fn:
                fn[g] += 1
            if p in fp:
                fp[p] += 1
    per = {}
    for c in classes:
        P = tp[c] / max(tp[c] + fp[c], 1)
        R = tp[c] / max(tp[c] + fn[c], 1)
        per[c] = {"p": P, "r": R, "f1": 2 * P * R / max(P + R, 1e-9), "support": tp[c] + fn[c]}
    return {"line_acc": ok / max(len(rows), 1), "word_acc": wok / max(words, 1),
            "macro_f1": float(np.mean([v["f1"] for v in per.values()])), "per_class": per, "n_lines": len(rows)}


def bootstrap(rows, ref_rows=None, n=1000, seed=42) -> dict:
    """95% CI over CVs (resampled with replacement); with ref_rows, also the paired difference."""
    classes = sorted({g for _, g, _, _ in rows}, key=L2I.get)
    by_cv, ref_cv = {}, {}
    for r in rows:
        by_cv.setdefault(r[0], []).append(r)
    for r in ref_rows or []:
        ref_cv.setdefault(r[0], []).append(r)
    cvs = sorted(by_cv)
    rng = np.random.default_rng(seed)
    keys = ("macro_f1", "line_acc", "word_acc")
    samples = {k: [] for k in keys}
    diffs = {k: [] for k in keys}
    for _ in range(n):
        pick = rng.choice(len(cvs), len(cvs))
        m = metrics([r for i in pick for r in by_cv[cvs[i]]], classes)
        for k in keys:
            samples[k].append(m[k])
        if ref_rows:
            mr = metrics([r for i in pick for r in ref_cv[cvs[i]]], classes)
            for k in keys:
                diffs[k].append(m[k] - mr[k])
    out = {f"{k}_ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}
    if ref_rows:
        for k, v in diffs.items():
            out[f"{k}_diff_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            out[f"{k}_p_le0"] = float(np.mean(np.asarray(v) <= 0))
    return out


# ----------------------------------------------------------------------------- post-processing
def smooth(labels: list[str], pages: list[int], k: int) -> list[str]:
    """A run of <= k lines whose neighbours before and after (same page) share one other label
    takes that label ("KINH NGHIỆM ... [1 line SKILLS] ... KINH NGHIỆM")."""
    out = list(labels)
    if k <= 0:
        return out
    i, n = 0, len(out)
    while i < n:
        j = i
        while j + 1 < n and out[j + 1] == out[i] and pages[j + 1] == pages[i]:
            j += 1
        if (j - i + 1 <= k and i > 0 and j + 1 < n and out[i - 1] == out[j + 1] != out[i]
                and pages[i - 1] == pages[i] == pages[j + 1] and out[i] not in ("NAME", "JOB_TITLE")):
            out[i:j + 1] = [out[i - 1]] * (j - i + 1)
        i = j + 1
    return out


# ----------------------------------------------------------------------------- models
class GRUTagger(nn.Module):
    def __init__(self, d_in: int, n_out: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.rnn = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_out)

    def forward(self, x):  # (1, T, d)
        h, _ = self.rnn(self.proj(x))
        return self.out(h)


def make_model(kind: str, d_in: int) -> nn.Module:
    n = len(LABELS)
    if kind == "logreg":
        return nn.Linear(d_in, n)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, n))
    return GRUTagger(d_in, n)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LineClassifier:
    """kind in {logreg, mlp, gru}; target in {gt, weak}; use_rule: rule label as input feature."""

    EPOCHS = {"logreg": 300, "mlp": 300, "gru": 40}

    def __init__(self, kind: str, target: str, use_rule: bool, seed: int = 42):
        self.kind, self.target, self.use_rule, self.seed = kind, target, use_rule, seed
        self.context = 0 if kind == "gru" else 1  # the GRU sees the whole sequence

    def _xy(self, d: Doc):
        X = doc_features(d, self.use_rule, self.context)
        if self.target == "gt":
            y = [L2I[ln.gt] if ln.gt is not None else -100 for ln in d.lines]
        else:
            y = [L2I[ln.rule] for ln in d.lines]
        return X, np.asarray(y, dtype=np.int64)

    def fit(self, docs: list[Doc]) -> LineClassifier:
        set_seed(self.seed)
        data = [self._xy(d) for d in docs]
        allX = np.concatenate([x for x, _ in data])
        self.mu, self.sd = allX.mean(0), allX.std(0) + 1e-6
        self.model = make_model(self.kind, allX.shape[1])
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-2 if self.kind == "logreg" else 3e-3, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        self.model.train()
        if self.kind == "gru":
            seqs = [(torch.tensor((x - self.mu) / self.sd)[None], torch.tensor(y)) for x, y in data]
            for _ in range(self.EPOCHS["gru"]):
                for i in np.random.permutation(len(seqs)):
                    x, y = seqs[i]
                    if (y >= 0).any():
                        opt.zero_grad()
                        loss_fn(self.model(x)[0], y).backward()
                        opt.step()
        else:
            X = torch.tensor((allX - self.mu) / self.sd)
            y = torch.tensor(np.concatenate([y for _, y in data]))
            for _ in range(self.EPOCHS[self.kind]):
                opt.zero_grad()
                loss_fn(self.model(X), y).backward()
                opt.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def proba(self, d: Doc) -> np.ndarray:
        x = torch.tensor((doc_features(d, self.use_rule, self.context) - self.mu) / self.sd)
        logits = self.model(x[None])[0] if self.kind == "gru" else self.model(x)
        return torch.softmax(logits, -1).numpy()

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


# ----------------------------------------------------------------------------- YOLO baseline
def yolo_preds(docs: list[Doc], split: str, weights: Path, imgsz: int, conf: float) -> tuple[dict, float, dict]:
    """Line labels from YOLO boxes, ms/page, and the boxes themselves {(cv, page): [(area, label, bbox pt)]}."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = model.names
    preds, times, page_boxes = {}, [], {}
    for d in docs:
        lab = {i: NONE for i in range(len(d.lines))}
        for page in sorted(d.labelled_pages):
            img = DATASET_DIR / "images" / split / f"{d.cv}_page_{page + 1:03d}.png"
            if not img.exists():
                continue
            t = time.perf_counter()
            r = model.predict(str(img), imgsz=imgsz, conf=conf, verbose=False)[0]
            times.append(time.perf_counter() - t)
            h, w = r.orig_shape
            W, H = d.page_size[page]
            boxes = []
            for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
                b = (x0 * W / w, y0 * H / h, x1 * W / w, y1 * H / h)
                boxes.append(((b[2] - b[0]) * (b[3] - b[1]), merge_label(names[int(c)]), b))
            page_boxes[(d.cv, page)] = sorted(boxes)
            lab.update(assign_words(d, page, page_boxes[(d.cv, page)], "pred"))
        preds[d.cv] = [lab[i] for i in range(len(d.lines))]
    return preds, (1000 * float(np.median(times[1:] or times)) if times else 0.0), page_boxes  # ms/page


# ----------------------------------------------------------------------------- experiment


def run(args) -> None:
    out_dir = args.out / date.today().isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    data = {s: load_split(s) for s in ("train", "val", "test")}
    print({s: (len(v), sum(len(d.lines) for d in v)) for s, v in data.items()}, f"{time.perf_counter() - t0:.0f}s")

    preds: dict[str, dict[str, dict]] = {s: {} for s in ("val", "test")}
    info: dict[str, dict] = {}
    for s in preds:
        preds[s]["rules"] = {d.cv: [ln.rule for ln in d.lines] for d in data[s]}
    pages = {s: {d.cv: [ln.page for ln in d.lines] for d in data[s]} for s in preds}

    # rule latency (parse + label one PDF), per page
    from cvparse.pdf_layout import SectionParser
    parser, n_pages, t = SectionParser(), 0, time.perf_counter()
    for d in data["test"]:
        parser.label_lines(ROOT / "data" / "raw" / "cv" / f"{d.cv}.pdf")
        n_pages += len(d.page_size)
    rule_ms = 1000 * (time.perf_counter() - t) / n_pages
    info["rules"] = {"params": 0, "ms_per_page": rule_ms}

    def best_k(method: str) -> int:
        def f(k):
            sm = {cv: smooth(v, pages["val"][cv], k) for cv, v in preds["val"][method].items()}
            return metrics(scored(data["val"], sm))["macro_f1"]
        return max(range(0, 4), key=lambda k: (f(k), -k))

    k = best_k("rules")
    for s in preds:
        preds[s]["rules+smooth"] = {cv: smooth(v, pages[s][cv], k) for cv, v in preds[s]["rules"].items()}
    info["rules+smooth"] = {**info["rules"], "k": k}

    variants = [("logreg", "gt", True), ("mlp", "gt", True), ("gru", "gt", True),
                ("mlp", "gt", False), ("gru", "gt", False), ("mlp", "weak", False), ("gru", "weak", False)]
    probas: dict[str, dict] = {}
    for kind, target, use_rule in variants:
        name = f"{kind}_{target}{'+rule' if use_rule else '-rule'}"
        runs = {}
        for seed in args.seeds:
            t = time.perf_counter()
            clf = LineClassifier(kind, target, use_rule, seed).fit(data["train"])
            fit_s = time.perf_counter() - t
            for s in preds:
                P = {d.cv: clf.proba(d) for d in data[s]}
                runs.setdefault(s, []).append(P)
            print(f"  {name} seed {seed}: fit {fit_s:.1f}s")
        # latency of features + forward on test (excludes the rule parser it reads from)
        t = time.perf_counter()
        for d in data["test"]:
            clf.proba(d)
        ms = 1000 * (time.perf_counter() - t) / n_pages
        seed_f1 = {s: [metrics(scored(data[s], {cv: [LABELS[j] for j in P[cv].argmax(1)] for cv in P}))["macro_f1"]
                       for P in runs[s]] for s in preds}
        for s in preds:  # report the first seed's predictions; seeds summarised as mean / std
            preds[s][name] = {cv: [LABELS[j] for j in p.argmax(1)] for cv, p in runs[s][0].items()}
        probas[name] = {s: runs[s][0] for s in preds}
        info[name] = {"params": clf.n_params(), "fit_s": fit_s, "ms_per_page": rule_ms + ms, "clf_ms_per_page": ms,
                      "macro_f1_seeds": {s: [float(np.mean(v)), float(np.std(v))] for s, v in seed_f1.items()},
                      "d_in": int(clf.mu.shape[0]), "epochs": LineClassifier.EPOCHS[kind]}

    # hybrid on the best GT model by val macro-F1
    gt_models = [n for n in probas if "_gt" in n]
    best = max(gt_models, key=lambda n: metrics(scored(data["val"], preds["val"][n]))["macro_f1"])

    def hybrid(s, tau):
        return {d.cv: [LABELS[p.argmax()] if p.max() >= tau else ln.rule
                       for ln, p in zip(d.lines, probas[best][s][d.cv])] for d in data[s]}

    taus = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    tau = max(taus, key=lambda t: metrics(scored(data["val"], hybrid("val", t)))["macro_f1"])
    for s in preds:
        preds[s]["hybrid"] = hybrid(s, tau)
    info["hybrid"] = {**info[best], "base": best, "tau": tau}
    k2 = best_k(best)
    for s in preds:
        preds[s][f"{best}+smooth"] = {cv: smooth(v, pages[s][cv], k2) for cv, v in preds[s][best].items()}
    info[f"{best}+smooth"] = {**info[best], "k": k2}

    # language models (one seed: each fit is minutes on the GPU)
    from training.lm_lines import LayoutLMv3Lines, PhoBERTLines, box_f1, refine_boxes
    for name in args.lm:
        t = time.perf_counter()
        clf = {"phobert": PhoBERTLines, "layoutlmv3": LayoutLMv3Lines}[name](seed=args.seeds[0]).fit(data["train"])
        fit_s = time.perf_counter() - t
        probas[name] = {s: {d.cv: clf.proba(d) for d in data[s]} for s in preds}
        t = time.perf_counter()
        for d in data["test"]:
            clf.proba(d)
        ms = 1000 * (time.perf_counter() - t) / n_pages
        for s in preds:
            preds[s][name] = {cv: [LABELS[j] for j in p.argmax(1)] for cv, p in probas[name][s].items()}
        info[name] = {"params": clf.n_params(), "fit_s": fit_s, "ms_per_page": ms, "epochs": clf.epochs,
                      "seed": args.seeds[0]}
        print(f"  {name}: fit {fit_s:.0f}s, {ms:.0f} ms/page")
        if name == "phobert":  # reused by scripts/plot_predictions.py and the pipeline P3
            # model weights live under models/ (metrics stay in out_dir)
            lm_dir = ROOT / "models" / "line_classifier" / out_dir.name
            clf.model.save_pretrained(lm_dir)
            clf.tok.save_pretrained(lm_dir)
        del clf
        torch.cuda.empty_cache()

    # YOLO rows, and YOLO boxes refined by the language model (pipeline P3): yolo:<stem>+<lm>
    from training.layout_lines import _gt_boxes
    gt_boxes = {}
    for d in data["test"]:
        for page in d.labelled_pages:
            W, H = d.page_size[page]
            gt_boxes[(d.cv, page)] = _gt_boxes(DATASET_DIR / "labels" / "test" / f"{d.cv}_page_{page + 1:03d}.txt", W, H)
    box_scores = {}
    for w in ([] if args.no_yolo else args.weights):  # one row per YOLO checkpoint: yolo:<stem>
        name = f"yolo:{w.parent.name}/{w.stem}"  # v3 and v5 share stems (yolo11s_coco)
        raw = {}
        for s in preds:
            preds[s][name], ms, raw[s] = yolo_preds(data[s], s, w, args.imgsz, args.conf)
        info[name] = {"weights": str(w), "conf": args.conf, "imgsz": args.imgsz,
                      "ms_per_page": ms, "note": "GPU predict on pre-rendered PNG; rendering not timed"}
        box_scores[name] = box_f1(raw["test"], gt_boxes)
        for lm in args.lm:
            fused = f"{name}+{lm}"
            ref = {s: {key: refine_boxes(d, key[1], bx, probas[lm][s][d.cv])
                       for d in data[s] for key, bx in raw[s].items() if key[0] == d.cv} for s in preds}
            for s in preds:
                lab = {d.cv: {i: NONE for i in range(len(d.lines))} for d in data[s]}
                for d in data[s]:
                    for (cv, page), bx in ref[s].items():
                        if cv == d.cv:
                            lab[cv].update(assign_words(d, page, bx, "pred"))
                preds[s][fused] = {cv: [v[i] for i in range(len(v))] for cv, v in lab.items()}
            info[fused] = {"ms_per_page": ms + info[lm]["ms_per_page"], "params": info[lm]["params"]}
            box_scores[fused] = box_f1(ref["test"], gt_boxes)
    info["_box_f1_test"] = box_scores

    results = {}
    for s in preds:
        ref = scored(data[s], preds[s]["rules"])
        for m, p in preds[s].items():
            rows = scored(data[s], p)
            res = metrics(rows)
            res.update(bootstrap(rows, None if m == "rules" else ref, n=args.boot))
            results.setdefault(m, {})[s] = res
    write_report(out_dir, results, info, args, data)


def write_report(out_dir: Path, results: dict, info: dict, args, data) -> None:
    def ci(r, k):
        a, b = r[f"{k}_ci"]
        return f"{100 * r[k]:.1f} [{100 * a:.1f}, {100 * b:.1f}]"

    lines = [f"# Layout experiments ({date.today().isoformat()})", "",
             "Line-level scores on PDF text lines with a YOLO-GT label; 95% bootstrap CI over CVs "
             f"({args.boot} resamples, seed 42). Δ = paired difference vs rules (95% CI).", "",
             "| method | val macro-F1 | val line acc | val word acc | test macro-F1 | test line acc | test word acc "
             "| Δ test macro-F1 | params | ms/page |", "|" + "---|" * 10]
    for m, r in results.items():
        v, t = r["val"], r["test"]
        d = t.get("macro_f1_diff_ci")
        delta = f"{100 * (t['macro_f1'] - results['rules']['test']['macro_f1']):+.1f} [{100 * d[0]:+.1f}, {100 * d[1]:+.1f}]" if d else "—"
        lines.append(f"| {m} | {ci(v, 'macro_f1')} | {ci(v, 'line_acc')} | {ci(v, 'word_acc')} | {ci(t, 'macro_f1')} "
                     f"| {ci(t, 'line_acc')} | {ci(t, 'word_acc')} | {delta} | {info[m].get('params', '—')} "
                     f"| {info[m].get('ms_per_page', 0):.1f} |")
    lines += ["", "## Per-class F1 (test)", "",
              "| class | support | " + " | ".join(results) + " |", "|" + "---|" * (len(results) + 2)]
    for c in results["rules"]["test"]["per_class"]:
        sup = results["rules"]["test"]["per_class"][c]["support"]
        lines.append(f"| {c} | {sup} | " + " | ".join(f"{100 * r['test']['per_class'].get(c, {}).get('f1', 0):.1f}"
                                                     for r in results.values()) + " |")
    lines += ["", "## Seed variation (macro-F1 mean ± std over seeds)", ""]
    for m, i in info.items():
        if "macro_f1_seeds" in i:
            v, t = i["macro_f1_seeds"]["val"], i["macro_f1_seeds"]["test"]
            lines.append(f"- {m}: val {100 * v[0]:.1f} ± {100 * v[1]:.1f}, test {100 * t[0]:.1f} ± {100 * t[1]:.1f}")
    if info.get("_box_f1_test"):
        lines += ["", "## Box P/R/F1 at IoU 0.5, same class (test)", "",
                  "| boxes | P | R | F1 | predicted | GT |", "|---|---|---|---|---|---|"]
        for m, b in info["_box_f1_test"].items():
            lines.append(f"| {m} | {100 * b['p']:.1f} | {100 * b['r']:.1f} | {100 * b['f1']:.1f} | {b['n_pred']} | {b['n_gt']} |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log = {"args": {k: str(v) for k, v in vars(args).items()}, "info": info, "results": results,
           "data": {s: {"cvs": len(v), "lines": sum(len(d.lines) for d in v),
                        "gt_lines": sum(ln.gt is not None for d in v for ln in d.lines)} for s, v in data.items()},
           "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}}
    (out_dir / "metrics.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines[:len(results) + 6]))
    print(f"-> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/layout_experiments")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--weights", type=Path, nargs="+", default=[ROOT / "models/layout_yolo_v2.pt"])
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--lm", nargs="*", default=["phobert", "layoutlmv3"], choices=["phobert", "layoutlmv3"],
                    help="language-model line classifiers (GPU); --lm with no value = none")
    args = ap.parse_args()
    torch.set_num_threads(4)
    run(args)


if __name__ == "__main__":
    main()
