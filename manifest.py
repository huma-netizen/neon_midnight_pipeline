#!/usr/bin/env python3
"""Stage 8: provenance manifest for every shipped image (kept PRIVATE - never put it in the ZIPs).

  python manifest.py [--allow-missing-license]
Writes dist/internal/manifest.csv and manifest.json: prompt, negative prompt, seed, model id + revision +
UNet sha256, hires/upscale settings, gate scores, final-file sha256, and the path of the saved license copy.
Needs: compliance/licenses/animagine-xl-4.0_LICENSE.txt (you save it; see the compliance checklist).
This is your evidence of the human choices (selection, review, curation) and of which model made what.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone

import config as C
import common

log = common.setup_logging("manifest")
LICENSE_FILE = C.LICENSE_COPIES / "animagine-xl-4.0_LICENSE.txt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing-license", action="store_true")
    ap.add_argument("--model-dir", help="local snapshot dir of the model (to hash the UNet); optional if cached")
    args = ap.parse_args()

    if not LICENSE_FILE.exists() and not args.allow_missing_license:
        raise SystemExit(f"missing license copy: {LICENSE_FILE}\n  save the license text you relied on, then rerun")
    fp = None
    cache = C.WORK / "model_fingerprint.json"
    if cache.exists():
        fp = common.read_json(cache)
    elif args.model_dir:
        from pathlib import Path
        d = Path(args.model_dir)
        fp = common.model_fingerprint(d, d.name)
    else:
        log.warning("no model fingerprint: run `python manifest.py --model-dir <HF snapshot dir>` once "
                    "(the dir name is the revision sha that generate.py logged)")
    approved = common.approved_stems()
    rows = []
    for p in sorted((C.WORK / "final").rglob("*.jpg")):
        sc_path = common.sidecar(p)
        if not sc_path.exists():
            log.error("no sidecar for %s - provenance gap", p.name)
            continue
        sc = common.read_json(sc_path)
        rows.append({
            "final_file": p.name, "final_sha256": common.sha256_file(p),
            "design_id": sc["design_id"], "design_title": sc["design_title"], "device": sc["device"],
            "source_stem": sc["stem"], "seed": sc["seed"], "prompt": sc["prompt"],
            "negative_prompt": sc["negative_prompt"], "steps": sc["steps"], "cfg": sc["cfg"],
            "sampler": sc["sampler"], "gen_size": f"{sc['width']}x{sc['height']}",
            "model_id": sc["model_id"], "model_revision": sc["model_revision"],
            "unet_sha256": (fp or {}).get("unet_sha256", ""),
            "hires_scale": sc.get("hires_scale"), "hires_denoise": sc.get("hires_denoise"),
            "upscaler": sc.get("upscaler"), "upscaler_sha256": sc.get("upscaler_sha256"),
            "blend_esrgan": sc.get("blend_esrgan"), "grain_std": sc.get("grain_std"),
            "crop_box": sc.get("crop_box"), "aesthetic": (sc.get("gate_raw", {}).get("metrics", {}) or {}).get("aesthetic_label"),
            "rank_score": sc.get("rank_score"), "human_approved": sc["stem"] in approved,
            "license_copy": str(LICENSE_FILE.relative_to(C.ROOT)), "loras": "none",
        })
    if not rows:
        log.error("no finals found")
        return 1
    out = C.DIST / "internal"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "manifest.json").write_text(json.dumps(
        {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pack": C.PACK_TITLE,
         "model_fingerprint": fp, "items": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    unapproved = [r["final_file"] for r in rows if not r["human_approved"]]
    if unapproved:
        log.warning("%d finals were not in approved.txt: %s", len(unapproved), unapproved[:3])
    log.info("manifest: %d items -> %s", len(rows), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
