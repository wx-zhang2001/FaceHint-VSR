"""Aggregation and Markdown/CSV reports for test.py and oracle.py."""
from __future__ import annotations

import csv

import numpy as np

BUCKETS = ((0, 64, "<64px"), (64, 128, "64-128px"), (128, 256, "128-256px"), (256, 1e9, ">=256px"))
SUMMARY_METRICS = ("psnr", "face_psnr", "face_psnr_later", "face_lpips", "id_gt", "hf_ratio", "t_err", "bg_delta",
                   "gate")


def bucket_of(px):
    for lo, hi, name in BUCKETS:
        if lo <= px < hi:
            return name
    return BUCKETS[-1][2]


def mean(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def _finite(*values):
    return all(v is not None and np.isfinite(v) for v in values)


def summarize(rows, conditions):
    """Mean of every condition/metric, overall and per face-size bucket, plus paired comparisons."""
    groups = {"all": rows}
    for _, _, name in BUCKETS:
        sel = [r for r in rows if r.get("bucket") == name]
        if sel:
            groups[name] = sel
    out = {}
    for gname, sel in groups.items():
        s = {"n": len(sel)}
        for c in conditions:
            for m in SUMMARY_METRICS:
                key = f"{c}/{m}"
                if any(key in r for r in sel):
                    s[key] = mean(r.get(key) for r in sel)
        for c in conditions:
            if c == "base":
                continue
            pairs = [(r.get(f"{c}/face_psnr"), r.get("base/face_psnr")) for r in sel]
            pairs = [p for p in pairs if _finite(*p)]
            if pairs:
                s[f"win_face_psnr/{c}"] = float(np.mean([a > b for a, b in pairs]))
        ids = [(r.get("ours/id_gt"), r.get("base/id_gt"), r.get("wrong/id_gt")) for r in sel]
        ids = [x for x in ids if _finite(*x)]
        if ids:
            s["win_id/ours"] = float(np.mean([a > b for a, b, _ in ids]))
            s["specificity_id"] = float(np.mean([a - w for a, _, w in ids]))
        drift = [abs(r["wrong/face_psnr"] - r["base/face_psnr"]) for r in sel
                 if _finite(r.get("wrong/face_psnr"), r.get("base/face_psnr"))]
        if drift:
            s["wrong_drift_face_psnr"] = float(np.mean(drift))
        out[gname] = s
    return out


def markdown(summary, title, conditions, labels=None, note=""):
    labels = labels or {}
    fmt = lambda v, sign="": f"{v:{sign}.4f}" if v is not None and np.isfinite(v) else "-"
    lines = [f"# {title}\n"]
    for gname, s in summary.items():
        lines.append(f"\n## {gname}（n={s['n']}）\n")
        conds = [c for c in conditions if any(k.startswith(c + "/") for k in s)]
        lines.append("| 指标 | " + " | ".join(labels.get(c, c) for c in conds) + " |")
        lines.append("|" + "---|" * (len(conds) + 1))
        for m in SUMMARY_METRICS:
            if not any(f"{c}/{m}" in s for c in conds):
                continue
            base = s.get(f"base/{m}")
            cells = []
            for c in conds:
                v = s.get(f"{c}/{m}")
                cell = fmt(v)
                if c != "base" and _finite(v, base) and m not in ("bg_delta", "gate"):
                    cell += f" ({fmt(v - base, '+')})"
                cells.append(cell)
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        extra = {k: v for k, v in s.items() if k.startswith(("win_", "specificity", "wrong_drift"))}
        if extra:
            lines.append("")
            lines += [f"- {k} = {v:.4f}" for k, v in extra.items()]
    lines.append("\n括号内为相对 base（FlashVSR+）的差值。" + note + "\n")
    return "\n".join(lines)


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
