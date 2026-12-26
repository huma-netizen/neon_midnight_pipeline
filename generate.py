#!/usr/bin/env python3
"""Stage 1: native-resolution generation with Animagine XL 4.0 (SDXL), one composition per device.

  python generate.py --design all --device all --n 8          # 20 designs x 3 devices x 8 = 480 images
  python generate.py --design nm01 --device phone --n 4 --seed-start 1000

Outputs: work/raw/<design>/<device>/<design>_<device>_s<seed>.png + .json (prompt, seed, model rev ...).
Resumable: existing files are skipped.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import numpy as np

import config as C
import common
from designs import BY_ID, DESIGNS, NEGATIVE, build_prompt

log = common.setup_logging("generate")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="all", help="design id (nm01..nm20) or 'all'")
    ap.add_argument("--device", default="all", choices=["all", *C.FORMATS])
    ap.add_argument("--n", type=int, default=8, help="candidates per design/device")
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--offload", action="store_true", help="enable_model_cpu_offload (for <12 GB VRAM)")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    designs = DESIGNS if args.design == "all" else [BY_ID[args.design]]
    devices = list(C.FORMATS) if args.device == "all" else [args.device]

    import torch
    pipe, revision, _local = common.load_sdxl(args.offload, args.allow_cpu)
    log.info("model %s @ %s", C.MODEL_ID, revision)
    if C.MODEL_REVISION == "main":
        log.warning("MODEL_REVISION is 'main'. Pin it to %s in config.py for reproducibility.", revision)

    made = skipped = failed = 0
    for d in designs:
        for dev in devices:
            fmt = C.FORMATS[dev]
            prompt = build_prompt(d, dev)
            out_dir = C.WORK / "raw" / d.id / dev
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(args.n):
                seed = args.seed_start + i
                stem = f"{d.id}_{dev}_s{seed}"
                out = out_dir / f"{stem}.png"
                if out.exists():
                    skipped += 1
                    continue
                try:
                    gen = torch.Generator("cpu").manual_seed(seed)   # CPU generator = reproducible across GPUs
                    t0 = time.time()
                    img = pipe(prompt=prompt, negative_prompt=NEGATIVE, width=fmt.gen_w, height=fmt.gen_h,
                               guidance_scale=C.CFG, num_inference_steps=C.STEPS, generator=gen).images[0]
                except torch.cuda.OutOfMemoryError:
                    log.error("CUDA OOM on %s; rerun with --offload", stem)
                    torch.cuda.empty_cache()
                    failed += 1
                    continue
                except Exception as e:  # noqa: BLE001 - keep the batch going, log the reason
                    log.error("generation failed for %s: %r", stem, e)
                    failed += 1
                    continue
                if float(np.asarray(img).std()) < 2.0:
                    log.error("%s came out blank/constant (VAE overflow?) - skipped", stem)
                    failed += 1
                    continue
                img.save(out, format="PNG")
                common.write_json(common.sidecar(out), {
                    "stem": stem, "stage": "raw", "design_id": d.id, "design_slug": d.slug,
                    "design_title": d.title, "subject": d.subject, "device": dev, "seed": seed,
                    "prompt": prompt, "negative_prompt": NEGATIVE, "steps": C.STEPS, "cfg": C.CFG,
                    "sampler": C.SAMPLER, "width": fmt.gen_w, "height": fmt.gen_h,
                    "model_id": C.MODEL_ID, "model_revision": revision,
                    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
                made += 1
                log.info("%s  %.1fs", stem, time.time() - t0)
    log.info("done: %d new, %d skipped, %d failed", made, skipped, failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
