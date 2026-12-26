#!/usr/bin/env python3
"""Stage 5: subject-aware crop to the exact device size + safe-zone enforcement, then encode the final JPEG.

  python crop_safe.py [--design nm01] [--device phone] [--dry-run]
Input : work/master/<design>/<device>/*.png   Output: work/final/<device>/<PackSlug>_<NN>_<slug>_<device>_<WxH>.jpg
For each design/device, candidates are tried best-rank first; the first one that satisfies every rule wins.

Rules (per device, see config.FORMATS):
  * every detected person box must lie fully inside the crop and inside fmt.person_box;
  * every detected face centre must lie inside fmt.face_x / fmt.face_y.
    PHONE: face_y starts at 32% of the height - BELOW the lock-screen clock band, not above it;
  * phone only: the top 30% and bottom 12% must be no busier than config.GATE['busy_ratio_max'] x the image average;
  * a design flagged subject="figure" with no person detected is rejected.
Detectors: dghs-imgutils (detect_person / detect_faces). If they cannot run, the candidate is REJECTED.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import List, Optional, Tuple

from PIL import Image

import config as C
import common
from designs import BY_ID, final_filename

log = common.setup_logging("crop")
Box = Tuple[float, float, float, float]


def window_size(w: int, h: int, fw: int, fh: int) -> Tuple[int, int]:
    """Largest window with aspect fw:fh that fits inside w x h."""
    if w * fh >= h * fw:
        return round(h * fw / fh), h
    return w, round(w * fh / fw)


def choose_window(size: Tuple[int, int], fmt: C.Fmt, persons: List[Box], faces: List[Box],
                  subject: str) -> Tuple[Optional[Tuple[int, int, int, int]], str]:
    """Pure geometry. Returns ((left, top, right, bottom) | None, reason)."""
    W, H = size
    cw, ch = window_size(W, H, fmt.final_w, fmt.final_h)
    if subject == "figure" and not persons:
        return None, "no_subject_detected"
    xs = range(0, W - cw + 1, 8) if cw < W else [0]
    ys = range(0, H - ch + 1, 4) if ch < H else [0]
    best, best_score, why = None, 1e9, "no_valid_window"
    px0, py0, px1, py1 = fmt.person_box
    for oy in ys:
        for ox in xs:
            ok = True
            for (x0, y0, x1, y1) in persons:
                rx0, ry0, rx1, ry1 = (x0 - ox) / cw, (y0 - oy) / ch, (x1 - ox) / cw, (y1 - oy) / ch
                if rx0 < px0 or ry0 < py0 or rx1 > px1 or ry1 > py1:
                    ok = False
                    why = "person_does_not_fit_safe_box"
                    break
            if not ok:
                continue
            for (x0, y0, x1, y1) in faces:
                fx, fy = ((x0 + x1) / 2 - ox) / cw, ((y0 + y1) / 2 - oy) / ch
                if not (fmt.face_x[0] <= fx <= fmt.face_x[1] and fmt.face_y[0] <= fy <= fmt.face_y[1]):
                    ok = False
                    why = "face_outside_allowed_zone"
                    break
            if not ok:
                continue
            # prefer the subject centred horizontally and the window centred on the free axis
            if persons:
                ux0, ux1 = min(p[0] for p in persons), max(p[2] for p in persons)
                score = abs(((ux0 + ux1) / 2 - ox) / cw - 0.5)
            else:
                score = abs((ox + cw / 2) / W - 0.5) + abs((oy + ch / 2) / H - 0.5)
            if score < best_score:
                best, best_score = (ox, oy, ox + cw, oy + ch), score
    if best is None:
        return None, why
    return best, "ok"


def detect_boxes(img: Image.Image) -> Tuple[List[Box], List[Box]]:
    from imgutils.detect.face import detect_faces
    from imgutils.detect.person import detect_person
    s = 1280 / max(img.size)
    small = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS) if s < 1 else img
    k = 1 / min(s, 1.0)
    persons = [tuple(v * k for v in b) for b, _l, _c in detect_person(small)]
    faces = [tuple(v * k for v in b) for b, _l, _c in detect_faces(small)]
    return persons, faces


def encode_jpeg(img: Image.Image, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="JPEG", quality=C.JPEG_QUALITY, subsampling=C.JPEG_SUBSAMPLING,
                            optimize=True, icc_profile=common.srgb_icc())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design")
    ap.add_argument("--device", choices=list(C.FORMATS))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from quality_gate import busy_ratios   # local import: pulls in cv2 only when this stage runs
    groups = defaultdict(list)
    for p in common.iter_images(C.WORK / "master", args.design, args.device):
        sc = common.read_json(common.sidecar(p))
        groups[(sc["design_id"], sc["device"])].append((float(sc.get("rank_score", 0.0)), p, sc))

    rejects, won = [], 0
    for (did, dev), cands in sorted(groups.items()):
        design, fmt = BY_ID[did], C.FORMATS[dev]
        out = C.WORK / "final" / dev / final_filename(design, dev)
        if out.exists():
            continue
        for rank, p, sc in sorted(cands, key=lambda t: -t[0]):
            try:
                img = Image.open(p).convert("RGB")
                persons, faces = detect_boxes(img)
                box, why = choose_window(img.size, fmt, persons, faces, design.subject)
                if box is None:
                    rejects.append((p.stem, why))
                    continue
                crop = img.crop(box)
                final = crop if crop.size == (fmt.final_w, fmt.final_h) else crop.resize(
                    (fmt.final_w, fmt.final_h), Image.LANCZOS)
                if fmt.top_band:
                    br = busy_ratios(final, fmt.top_band, fmt.bottom_band)
                    bad = {k: v for k, v in br.items() if v > C.GATE["busy_ratio_max"]}
                    if bad:
                        rejects.append((p.stem, f"quiet_band_too_busy={bad}"))
                        continue
                if args.dry_run:
                    log.info("WOULD WRITE %s from %s crop=%s", out.name, p.stem, box)
                else:
                    encode_jpeg(final, out)
                    sc.update({"stage": "final", "final_file": out.name, "crop_box": list(box),
                               "persons": len(persons), "faces": len(faces),
                               "jpeg": {"quality": C.JPEG_QUALITY, "subsampling": C.JPEG_SUBSAMPLING,
                                        "icc": "sRGB"}, "final_size": [fmt.final_w, fmt.final_h]})
                    common.write_json(common.sidecar(out), sc)
                    log.info("final %s  (from %s)", out.name, p.stem)
                won += 1
                break
            except Exception as e:  # noqa: BLE001
                rejects.append((p.stem, f"error:{e!r}"))
        else:
            log.warning("NO candidate passed for %s/%s - pick another raw, or regenerate", did, dev)
    rep = C.WORK / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    with open(rep / "crop_rejects.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("stem", "reason"), *rejects])
    log.info("finals written: %d ; rejected candidates: %d (see %s)", won, len(rejects), rep / "crop_rejects.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
