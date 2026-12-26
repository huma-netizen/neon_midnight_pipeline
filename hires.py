#!/usr/bin/env python3
"""Stage 3: img2img hires pass (x1.5, denoise 0.35-0.45) on APPROVED raw images only.

  python hires.py                # every stem listed in work/approved.txt
  python hires.py --offload      # <12 GB VRAM
Input  : work/raw/<design>/<device>/<stem>.png (+ .json)
Output : work/hires/<design>/<device>/<stem>.png (+ .json)
Note: the model card warns quality degrades above 1024-class resolutions. The hires pass keeps denoise
low so it refines rather than re-composes; if tablet (1536x1536) shows doubled forms, lower
HIRES_SCALE for tablet or HIRES_DENOISE in config.py.
"""
from __future__ import annotations

import argparse

from PIL import Image

import config as C
import common

log = common.setup_logging("hires")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design")
    ap.add_argument("--device", choices=list(C.FORMATS))
    ap.add_argument("--all", action="store_true", help="ignore approved.txt (wasteful)")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()
    if not 0.35 <= C.HIRES_DENOISE <= 0.45:
        log.warning("HIRES_DENOISE=%s is outside the 0.35-0.45 band", C.HIRES_DENOISE)

    approved = common.approved_stems()
    todo = [p for p in common.iter_images(C.WORK / "raw", args.design, args.device)
            if args.all or p.stem in approved]
    if not todo:
        log.error("nothing to do - work/approved.txt is empty or missing")
        return 1

    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline
    base, revision, _ = common.load_sdxl(args.offload, args.allow_cpu)
    i2i = StableDiffusionXLImg2ImgPipeline.from_pipe(base)
    i2i.enable_vae_tiling()

    ok = bad = 0
    for p in todo:
        out = C.WORK / "hires" / p.relative_to(C.WORK / "raw")
        if out.exists():
            continue
        try:
            sc = common.read_json(common.sidecar(p))
            fmt = C.FORMATS[sc["device"]]
            src = Image.open(p).convert("RGB")
            up = src.resize((fmt.hires_w, fmt.hires_h), Image.LANCZOS)
            gen = torch.Generator("cpu").manual_seed(int(sc["seed"]))
            res = i2i(prompt=sc["prompt"], negative_prompt=sc["negative_prompt"], image=up,
                      strength=C.HIRES_DENOISE, guidance_scale=C.CFG, num_inference_steps=C.STEPS,
                      generator=gen).images[0]
            if res.size != (fmt.hires_w, fmt.hires_h):
                raise RuntimeError(f"unexpected size {res.size}")
            out.parent.mkdir(parents=True, exist_ok=True)
            res.save(out, format="PNG")
            sc.update({"stage": "hires", "hires_scale": C.HIRES_SCALE, "hires_denoise": C.HIRES_DENOISE,
                       "hires_size": [fmt.hires_w, fmt.hires_h], "hires_model_revision": revision})
            common.write_json(common.sidecar(out), sc)
            ok += 1
            log.info("hires %s -> %dx%d", p.stem, *res.size)
        except torch.cuda.OutOfMemoryError:
            log.error("CUDA OOM on %s; rerun with --offload", p.stem)
            torch.cuda.empty_cache()
            bad += 1
        except Exception as e:  # noqa: BLE001
            log.error("hires failed for %s: %r", p.stem, e)
            bad += 1
    log.info("done: %d ok, %d failed", ok, bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
