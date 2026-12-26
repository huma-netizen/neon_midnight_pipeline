#!/usr/bin/env python3
"""Quality gate. Automated PRE-FILTER only - a human still reviews every keeper.

  python quality_gate.py --stage raw   [--auto-approve-top 1]   # filters + ranks work/raw, writes contact sheets
  python quality_gate.py --stage final                          # re-checks work/final (exact size, text, NSFW, dupes, quiet bands)

Checks (all thresholds in config.GATE; CALIBRATE them on your own images):
  blur (Laplacian variance vs its group median) | anime aesthetic percentile | NSFW (nsfwjs + anime_rating)
  faces/hands/people counts | text/watermark boxes (OCR detector) | exposure | near-duplicates (phash)
Detectors come from dghs-imgutils and download their ONNX models from Hugging Face on first use.
FAIL-CLOSED: if the NSFW or text detector cannot run, the image fails.
What this cannot do: count fingers, judge anatomy, or tell whether an image is actually beautiful.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw

import config as C
import common
from designs import BY_ID

log = common.setup_logging("gate")
G = C.GATE


# ----------------------------------------------------------------------------- metrics
def _gray_small(img: Image.Image, long_side: int = 1024) -> np.ndarray:
    s = long_side / max(img.size)
    im = img if s >= 1 else img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)


def lap_var(img: Image.Image) -> float:
    return float(cv2.Laplacian(_gray_small(img), cv2.CV_64F).var())


def edge_density(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return float(np.mean(np.hypot(gx, gy)))


def busy_ratios(img: Image.Image, top: float, bottom: float) -> Dict[str, float]:
    """Edge density of the quiet bands relative to the whole image (1.0 = as busy as average)."""
    g = _gray_small(img)
    whole = edge_density(g) + 1e-6
    h = g.shape[0]
    out = {}
    if top > 0:
        out["busy_top"] = edge_density(g[: int(h * top)]) / whole
    if bottom > 0:
        out["busy_bottom"] = edge_density(g[int(h * (1 - bottom)):]) / whole
    return out


def _try(name: str, fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log.error("detector '%s' unavailable: %r", name, e)
        return None


def detector_metrics(img: Image.Image, want_hands: bool, want_people: bool) -> dict:
    m: dict = {}
    small = img if max(img.size) <= 1280 else img.resize(
        (int(img.width * 1280 / max(img.size)), int(img.height * 1280 / max(img.size))), Image.LANCZOS)

    def nsfw():
        from imgutils.validate import anime_rating_score, nsfw_pred_score
        n = dict(nsfw_pred_score(small))
        r = dict(anime_rating_score(small))
        return n, r

    res = _try("nsfw", nsfw)
    if res is not None:
        n, r = res
        m["nsfwjs_unsafe"] = float(sum(n.get(k, 0.0) for k in ("porn", "hentai", "sexy")))
        m["rating_safe"] = r.get("safe")

    def text():
        from imgutils.ocr import detect_text_with_ocr
        return detect_text_with_ocr(small)

    t = _try("text", text)
    m["text_max_conf"] = None if t is None else max([b[2] for b in t], default=0.0)

    def aesth():
        from imgutils.metrics import anime_dbaesthetic
        label, pct = anime_dbaesthetic(small)
        return label, float(pct)

    a = _try("aesthetic", aesth)
    if a is not None:
        m["aesthetic_label"], m["aesthetic_pct"] = a

    def faces():
        from imgutils.detect.face import detect_faces
        return detect_faces(small)

    f = _try("faces", faces)
    m["n_faces"] = None if f is None else len(f)

    if want_hands:
        def hands():
            from imgutils.detect.hand import detect_hands
            return detect_hands(small)
        h = _try("hands", hands)
        m["n_hands"] = None if h is None else len(h)
    if want_people:
        def people():
            from imgutils.detect.person import detect_person
            return detect_person(small)
        p = _try("people", people)
        if p is None:
            m["n_people"] = None
        else:
            area = small.width * small.height
            m["n_people"] = len(p)
            m["person_max_area"] = max([(b[2] - b[0]) * (b[3] - b[1]) / area for (b, _l, _s) in p], default=0.0)
    return m


def luma_mean(img: Image.Image) -> float:
    return float(np.asarray(img.convert("L")).mean())


def phash(img: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(img.convert("RGB"), hash_size=16)


def near_duplicates(hashes: Dict[str, imagehash.ImageHash], rank: Dict[str, float]) -> Dict[str, str]:
    """Return {loser_key: winner_key}. Lower-ranked of a near-duplicate pair loses."""
    keys = sorted(hashes, key=lambda k: -rank.get(k, 0.0))
    losers: Dict[str, str] = {}
    for i, a in enumerate(keys):
        if a in losers:
            continue
        for b in keys[i + 1:]:
            if b not in losers and (hashes[a] - hashes[b]) <= G["dup_hamming_max"]:
                losers[b] = a
    return losers


# ----------------------------------------------------------------------------- decisions
def decide(m: dict, subject: str, device: str) -> List[str]:
    why: List[str] = []
    # fail-closed checks
    if m.get("nsfwjs_unsafe") is None or m.get("rating_safe") is None:
        why.append("nsfw_check_unavailable")
    else:
        if m["nsfwjs_unsafe"] > G["nsfwjs_unsafe_max"]:
            why.append(f"nsfwjs_unsafe={m['nsfwjs_unsafe']:.2f}")
        if (1 - m["rating_safe"]) > G["anime_rating_unsafe_max"]:
            why.append(f"anime_rating_unsafe={1 - m['rating_safe']:.2f}")
    if m.get("text_max_conf") is None:
        why.append("text_check_unavailable")
    elif m["text_max_conf"] >= G["text_conf_max"]:
        why.append(f"text_or_watermark={m['text_max_conf']:.2f}")
    # quality
    if m.get("aesthetic_pct") is not None and m["aesthetic_pct"] < G["aesthetic_min_percentile"]:
        why.append(f"aesthetic={m['aesthetic_label']}:{m['aesthetic_pct']:.2f}")
    if m.get("blur_ratio") is not None and m["blur_ratio"] < G["blur_ratio_min"]:
        why.append(f"blurry_ratio={m['blur_ratio']:.2f}")
    if not (G["min_mean_luma"] <= m["luma"] <= G["max_mean_luma"]):
        why.append(f"exposure_luma={m['luma']:.0f}")
    # anatomy-ish heuristics (cannot count fingers)
    if (m.get("n_faces") or 0) > G["max_faces"]:
        why.append(f"faces={m['n_faces']}")
    if (m.get("n_hands") or 0) > G["max_hands"]:
        why.append(f"hands={m['n_hands']}")
    if subject == "figure":
        if m.get("n_people") is None:
            why.append("people_check_unavailable")
        elif m["n_people"] == 0:
            why.append("no_person_detected")
        elif m["n_people"] > G["max_people_figure"]:
            why.append(f"people={m['n_people']}")
    else:
        if (m.get("person_max_area") or 0) > G["scenery_person_area_max"]:
            why.append(f"unexpected_large_person={m['person_max_area']:.2f}")
    for k, lim in (("busy_top", G["busy_ratio_max"]), ("busy_bottom", G["busy_ratio_max"])):
        if m.get(k) is not None and m[k] > lim:
            why.append(f"{k}={m[k]:.2f}")
    return why


def rank_score(m: dict) -> float:
    a = m.get("aesthetic_pct") or 0.0
    b = min(m.get("blur_ratio") or 0.0, 1.5) / 1.5
    return round(0.7 * a + 0.3 * b, 4)


# ----------------------------------------------------------------------------- contact sheets
def contact_sheet(items: List[dict], out: Path, thumb: int = 256, cols: int = 4) -> None:
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 16)), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for i, it in enumerate(items):
        im = Image.open(it["path"]).convert("RGB")
        im.thumbnail((thumb, thumb))
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 16)
        sheet.paste(im, (x + (thumb - im.width) // 2, y))
        dr.text((x + 2, y + thumb + 2), f"{it['stem'].split('_s')[-1]} r={it['rank']:.2f}", fill=(220, 220, 220))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)


# ----------------------------------------------------------------------------- stages
def stage_raw(args) -> int:
    paths = list(common.iter_images(C.WORK / "raw", args.design, args.device))
    if not paths:
        log.error("no raw images under %s", C.WORK / "raw")
        return 1
    rows: List[dict] = []
    for p in paths:
        try:
            sc = common.read_json(common.sidecar(p))
            img = Image.open(p).convert("RGB")
            subject = sc.get("subject") or BY_ID[sc["design_id"]].subject
            m = {"luma": luma_mean(img), "lap_var": lap_var(img)}
            m.update(detector_metrics(img, want_hands=True, want_people=True))
            rows.append({"path": p, "stem": p.stem, "design": sc["design_id"], "device": sc["device"],
                         "subject": subject, "m": m, "img_hash": phash(img)})
        except Exception as e:  # noqa: BLE001
            log.error("could not analyse %s: %r", p.name, e)
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["design"], r["device"])].append(r)
    for g in groups.values():
        med = statistics.median(x["m"]["lap_var"] for x in g) or 1.0
        for r in g:
            r["m"]["blur_ratio"] = r["m"]["lap_var"] / med
    for r in rows:
        r["why"] = decide(r["m"], r["subject"], r["device"])
        r["pass"] = not r["why"]
        r["rank"] = rank_score(r["m"])

    # near-duplicates between the top candidate of each design (same device)
    for dev in C.FORMATS:
        tops = {}
        for (d, v), g in groups.items():
            if v != dev:
                continue
            passing = sorted([x for x in g if x["pass"]], key=lambda x: -x["rank"])
            if passing:
                tops[passing[0]["stem"]] = passing[0]
        losers = near_duplicates({k: v["img_hash"] for k, v in tops.items()}, {k: v["rank"] for k, v in tops.items()})
        for loser, winner in losers.items():
            tops[loser]["why"].append(f"near_duplicate_of={winner}")
            tops[loser]["pass"] = False

    rep = C.WORK / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    with open(rep / "raw_gate.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "design", "device", "pass", "rank", "aesthetic", "blur_ratio", "reasons"])
        for r in sorted(rows, key=lambda x: (x["design"], x["device"], -x["rank"])):
            w.writerow([r["stem"], r["design"], r["device"], int(r["pass"]), r["rank"],
                        r["m"].get("aesthetic_label", ""), round(r["m"].get("blur_ratio", 0), 2), ";".join(r["why"])])
            sc_path = common.sidecar(r["path"])
            sc = common.read_json(sc_path)
            sc["gate_raw"] = {"pass": r["pass"], "reasons": r["why"], "rank": r["rank"],
                              "metrics": {k: v for k, v in r["m"].items()}}
            sc["rank_score"] = r["rank"]
            common.write_json(sc_path, sc)

    approved = set(common.approved_stems())
    for (d, v), g in sorted(groups.items()):
        ok = sorted([x for x in g if x["pass"]], key=lambda x: -x["rank"])
        contact_sheet([{"path": x["path"], "stem": x["stem"], "rank": x["rank"]} for x in ok[:12]],
                      rep / "contact" / f"{d}_{v}.jpg")
        log.info("%s/%s: %d analysed, %d pass", d, v, len(g), len(ok))
        if args.auto_approve_top:
            approved.update(x["stem"] for x in ok[: args.auto_approve_top])
    if args.auto_approve_top:
        (C.WORK / "approved.txt").write_text(
            "# one stem per line; edit by hand after looking at work/reports/contact/*.jpg\n"
            + "\n".join(sorted(approved)) + "\n", encoding="utf-8")
        log.info("approved.txt now lists %d stems - REVIEW THE CONTACT SHEETS before trusting it", len(approved))
    log.info("report: %s", rep / "raw_gate.csv")
    return 0


def stage_final(args) -> int:
    paths = list(common.iter_images(C.WORK / "final", args.design, args.device))
    if not paths:
        log.error("no images under %s", C.WORK / "final")
        return 1
    rows = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        dev = next((d for d in C.FORMATS if f"_{d}_" in p.name), None)
        fmt = C.FORMATS.get(dev)
        sc = common.read_json(common.sidecar(p)) if common.sidecar(p).exists() else {}
        m = {"luma": luma_mean(img), "lap_var": lap_var(img)}
        m.update(detector_metrics(img, want_hands=False, want_people=False))
        if fmt and fmt.top_band:
            m.update(busy_ratios(img, fmt.top_band, fmt.bottom_band))
        why = []
        if fmt is None or img.size != (fmt.final_w, fmt.final_h):
            why.append(f"wrong_size={img.size}")
        rows.append({"path": p, "name": p.name, "device": dev, "m": m, "why": why,
                     "subject": sc.get("subject", "none"), "hash": phash(img),
                     "rank": float(sc.get("rank_score", 0.0))})
    by_dev: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_dev[r["device"]].append(r)
    for dev, g in by_dev.items():
        med = statistics.median(x["m"]["lap_var"] for x in g) or 1.0
        for r in g:
            r["m"]["blur_ratio"] = r["m"]["lap_var"] / med
            r["why"] += decide(r["m"], r["subject"], dev)
        losers = near_duplicates({r["name"]: r["hash"] for r in g}, {r["name"]: r["rank"] for r in g})
        for r in g:
            if r["name"] in losers:
                r["why"].append(f"near_duplicate_of={losers[r['name']]}")
    rep = C.WORK / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    bad = 0
    with open(rep / "final_gate.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "pass", "reasons"])
        for r in rows:
            w.writerow([r["name"], int(not r["why"]), ";".join(r["why"])])
            bad += bool(r["why"])
    log.info("final gate: %d files, %d flagged -> %s", len(rows), bad, rep / "final_gate.csv")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["raw", "final"], required=True)
    ap.add_argument("--design")
    ap.add_argument("--device", choices=list(C.FORMATS))
    ap.add_argument("--auto-approve-top", type=int, default=0,
                    help="raw stage: append the top-N passing stems per design/device to approved.txt")
    args = ap.parse_args()
    return stage_raw(args) if args.stage == "raw" else stage_final(args)


if __name__ == "__main__":
    raise SystemExit(main())
