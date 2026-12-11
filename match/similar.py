"""Near-identical CVs for the same position: duplicate flags, score spread and rank stability.

    python -m match.similar                       # all sample JDs -> outputs/match/similar.json
    python -m match.similar --no-semantic         # without the E5 model (semantic weight 0)
    python -m match.similar --selfcheck

1. Near-duplicates: CVs whose word 3-shingle Jaccard >= threshold (match.yaml near_duplicate) form a
   group (same person applying twice, copied CV, untouched template). Matcher.rank flags them (dup_of).
2. Spread: for each JD, the CVs of the JD's own position are scored together. Reported per scoring
   variant: score range and standard deviation, and the share of neighbouring ranks closer than `--eps`
   (CVs HR cannot tell apart by the number). A variant that separates similar CVs has a low tie share.
3. Stability: the same CVs ranked alone (pool = the group) and inside the full collection; Kendall tau
   between the two orders. tau < 1 means the order of two candidates depends on who else applied
   (minmax scaling of the semantic factor); semantic_scale.mode = fixed keeps tau = 1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def shingles(text: str, n: int) -> set:
    w = text.split()
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


def near_duplicates(ids: list[str], texts: list[str], n: int = 3, threshold: float = 0.8) -> dict[str, str]:
    """id -> first id of its group, for ids that have at least one near-duplicate (single link)."""
    sh = [shingles(t, n) for t in texts]
    parent = list(range(len(ids)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = sh[i], sh[j]
            if min(len(a), len(b)) < threshold * max(len(a), len(b)):   # sizes too different to reach the threshold
                continue
            inter = len(a & b)
            if inter and inter / (len(a) + len(b) - inter) >= threshold:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(ids)):
        groups.setdefault(root(i), []).append(i)
    return {ids[i]: ids[min(g)] for g in groups.values() if len(g) > 1 for i in g}


def kendall_tau(a: list[str], b: list[str]) -> float:
    """Rank correlation of two orderings of the same items (1 = same order, -1 = reversed)."""
    pos = {x: i for i, x in enumerate(b)}
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += 1 if pos[a[i]] < pos[a[j]] else -1
    return s / (n * (n - 1) / 2) if n > 1 else 1.0


def spread(scores: list[float], eps: float) -> dict:
    s = np.sort(np.array(scores))[::-1]
    gaps = -np.diff(s)
    return {"n": len(s), "range": round(float(s[0] - s[-1]), 4) if len(s) else 0.0,
            "std": round(float(s.std()), 4) if len(s) else 0.0,
            "tie_share": round(float((gaps < eps).mean()), 4) if len(gaps) else 0.0}


def analyse(matcher, jd, variants: dict, eps: float) -> dict:
    """Spread and stability for the CVs that share the JD's position (industry when the position has < 5 CVs)."""
    group = {c.cv for c in matcher.cvs if jd.position and c.position == jd.position}
    level = "position"
    if len(group) < 5:
        group, level = {c.cv for c in matcher.cvs if jd.industry and c.industry == jd.industry}, "industry"
    out = {"position": jd.position, "industry": jd.industry, "group_level": level, "n_group": len(group), "variants": {}}
    if len(group) < 2:
        return out
    for name, (w, scale) in variants.items():
        full = [m for m in matcher.rank(jd, None, weights=w, scale=scale) if m.cv in group]
        alone = matcher.rank(jd, None, weights=w, pool=group, scale=scale)
        out["variants"][name] = {**spread([m.score for m in full], eps),
                                 "tau_alone_vs_full": round(kendall_tau([m.cv for m in full], [m.cv for m in alone]), 4)}
    return out


def main() -> None:
    from .jd import FACTORS, OUT_DIR, ROOT, Matcher, parse_jd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jd-dir", type=Path, default=ROOT / "data" / "external" / "jd_samples")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--eps", type=float, default=0.01, help="scores closer than this count as a tie")
    ap.add_argument("--no-semantic", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        return _selfcheck()

    matcher = Matcher(cache_dir=args.out)
    dups = matcher.duplicates()
    groups: dict[str, list[str]] = {}
    for cv, rep in dups.items():
        groups.setdefault(rep, []).append(cv)
    full = dict(matcher.cfg["weights"])
    variants = {"skills_only": ({"skills": 1.0}, None),
                "factors_no_semantic": ({k: v for k, v in full.items() if k != "semantic"}, None)}
    cos_all = []
    if not args.no_semantic:
        # fixed scale calibrated on this collection: 1st / 99th percentile of the cosines over all sample JDs
        for p in sorted(args.jd_dir.glob("*.txt")):
            jd = parse_jd(p.stem, p.read_text(encoding="utf-8"), matcher.vocab, matcher.cfg)
            cos_all += [m.parts["cosine"] for m in matcher.rank(jd, None, weights={"semantic": 1.0})]
        lo, hi = (round(float(x), 3) for x in np.percentile(cos_all, [1, 99]))
        fixed = {"mode": "fixed", "lo": lo, "hi": hi}
        print(f"cosine E5: p1 {lo}, p99 {hi}  (đặt vào match.yaml semantic_scale nếu muốn dùng mode: fixed)")
        variants = {"semantic_only": ({"semantic": 1.0}, {"mode": "minmax"}), **variants,
                    "full_minmax": (full, {"mode": "minmax"}), "full_fixed": (full, fixed)}
    report = {"near_duplicate": {**matcher.cfg["near_duplicate"], "n_cv": len(matcher.cvs), "n_flagged": len(dups),
                                 "groups": sorted(groups.values(), key=len, reverse=True)},
              "eps": args.eps, "semantic_scale": matcher.cfg["semantic_scale"], "factors": list(FACTORS),
              "suggested_fixed_scale": variants["full_fixed"][1] if "full_fixed" in variants else None, "jd": {}}
    print(f"gần trùng: {len(dups)} CV trong {len(groups)} nhóm (Jaccard >= {matcher.cfg['near_duplicate']['threshold']})")
    for p in sorted(args.jd_dir.glob("*.txt")):
        jd = parse_jd(p.stem, p.read_text(encoding="utf-8"), matcher.vocab, matcher.cfg)
        r = report["jd"][p.stem] = analyse(matcher, jd, variants, args.eps)
        print(f"\n{p.stem}: {r['n_group']} CV cùng {r['group_level']} ({jd.position})")
        for name, v in r["variants"].items():
            print(f"  {name:<20} range {v['range']:.3f}  std {v['std']:.3f}  tie {v['tie_share']:.0%}  tau {v['tau_alone_vs_full']:.3f}")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "similar.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {out}")


def _selfcheck() -> None:
    base = "kinh nghiệm làm việc tại công ty abc với vai trò kế toán tổng hợp lập báo cáo tài chính hằng tháng " * 3
    d = near_duplicates(["a", "b", "c"], [base, base + "thêm một dòng", "một cv hoàn toàn khác về thiết kế đồ họa"])
    assert d == {"a": "a", "b": "a"}, d
    assert kendall_tau(["x", "y", "z"], ["x", "y", "z"]) == 1.0 and kendall_tau(["x", "y", "z"], ["z", "y", "x"]) == -1.0
    s = spread([0.9, 0.895, 0.5], 0.01)
    assert s["tie_share"] == 0.5 and s["range"] == 0.4, s
    print("similar selfcheck OK")


if __name__ == "__main__":
    main()
