#!/usr/bin/env python3
"""Stage 4: ESRGAN anime 6B (4x, via spandrel) -> resize to 2x of the hires image -> 70/30 blend with
Lanczos -> luminance grain (dither) -> 8-bit PNG "master".

  python upscale.py                                   # spandrel backend (default)
  python upscale.py --backend ncnn --ncnn /path/realesrgan-ncnn-vulkan   # no-PyTorch alternative
Input : work/hires/...   Output: work/master/<design>/<device>/<stem>.png (+ .json)

Why spandrel and not `realesrgan`/`basicsr`: basicsr is poorly maintained and commonly fails to import
against recent torchvision (functional_tensor error). spandrel loads the same .pth without it.
The ncnn-vulkan binary needs its `models/` folder next to it and contains `realesrgan-x4plus-anime`
(verify the file names in your download).
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import config as C
import common

log = common.setup_logging("upscale")


def tiled_upscale(scale: int, arr: np.ndarray, tile: int, pad: int, run_tile) -> np.ndarray:
    """Upscale `arr` (H,W,3 uint8) tile by tile. `run_tile(sub_arr)->uint8 array of sub*scale`.
    Overlap (pad) is computed then discarded, so tile borders never reach the output."""
    h, w = arr.shape[:2]
    out = np.empty((h * scale, w * scale, 3), np.uint8)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, h), min(x1 + pad, w)
            o = run_tile(arr[ya:yb, xa:xb])
            oy, ox = (y0 - ya) * scale, (x0 - xa) * scale
            out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = o[oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]
    return out


def blend_and_grain(esr: np.ndarray, lan: np.ndarray, ratio: float, grain_std: float, seed: int) -> np.ndarray:
    """out = ratio*esr + (1-ratio)*lan + luminance noise, then quantise (the noise acts as dither)."""
    assert esr.shape == lan.shape
    rng = np.random.default_rng(seed)
    out = np.empty_like(esr)
    for y in range(0, esr.shape[0], 512):   # strips keep RAM use low
        a = esr[y:y + 512].astype(np.float32)
        b = lan[y:y + 512].astype(np.float32)
        mix = ratio * a + (1.0 - ratio) * b
        if grain_std > 0:
            mix += rng.normal(0.0, grain_std, size=mix.shape[:2] + (1,)).astype(np.float32)
        out[y:y + 512] = np.clip(np.rint(mix), 0, 255).astype(np.uint8)
    return out


def make_spandrel_runner(device: str):
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader
    if not C.ESRGAN_WEIGHTS.exists():
        raise SystemExit(f"weights missing: {C.ESRGAN_WEIGHTS}\n  download: {C.ESRGAN_WEIGHTS_URL}")
    model = ModelLoader().load_from_file(C.ESRGAN_WEIGHTS)
    if not isinstance(model, ImageModelDescriptor):
        raise SystemExit("weights did not load as an image-to-image model")
    model.to(device).eval()
    half = device == "cuda" and model.supports_half
    if half:
        model.half()
    log.info("loaded %s scale=%dx half=%s device=%s", C.ESRGAN_WEIGHTS.name, model.scale, half, device)

    def run_tile(sub: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(sub).to(device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        if half:
            t = t.half()
        with torch.inference_mode():
            o = model(t)
        return o.squeeze(0).permute(1, 2, 0).float().clamp_(0, 1).mul_(255.0).round_().byte().cpu().numpy()

    return model.scale, run_tile


def make_ncnn_runner(binary: Path):
    def run_tile(sub: np.ndarray) -> np.ndarray:
        with tempfile.TemporaryDirectory() as td:
            i, o = Path(td) / "in.png", Path(td) / "out.png"
            Image.fromarray(sub).save(i)
            subprocess.run([str(binary), "-i", str(i), "-o", str(o), "-n", "realesrgan-x4plus-anime",
                            "-s", "4", "-f", "png"], check=True, capture_output=True)
            return np.asarray(Image.open(o).convert("RGB"))
    return 4, run_tile


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["spandrel", "ncnn"], default="spandrel")
    ap.add_argument("--ncnn", type=Path, help="path to realesrgan-ncnn-vulkan binary")
    ap.add_argument("--design")
    ap.add_argument("--device", choices=list(C.FORMATS))
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    todo = [p for p in common.iter_images(C.WORK / "hires", args.design, args.device)
            if not (C.WORK / "master" / p.relative_to(C.WORK / "hires")).exists()]
    if not todo:
        log.info("nothing to upscale")
        return 0
    if args.backend == "ncnn":
        if not args.ncnn or not args.ncnn.exists():
            raise SystemExit("--ncnn <path to realesrgan-ncnn-vulkan> is required for the ncnn backend")
        scale, run_tile = make_ncnn_runner(args.ncnn)
        tile = 1024          # ncnn tiles internally too; bigger chunks = fewer process launches
    else:
        import torch
        dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
        scale, run_tile = make_spandrel_runner(dev)
        tile = C.ESRGAN_TILE

    ok = bad = 0
    for p in todo:
        try:
            sc = common.read_json(common.sidecar(p))
            fmt = C.FORMATS[sc["device"]]
            src = Image.open(p).convert("RGB")
            arr = np.asarray(src)
            big = tiled_upscale(scale, arr, tile, C.ESRGAN_TILE_PAD, run_tile)
            target = (fmt.master_w, fmt.master_h)
            esr = np.asarray(Image.fromarray(big).resize(target, Image.LANCZOS))
            lan = np.asarray(src.resize(target, Image.LANCZOS))
            out_arr = blend_and_grain(esr, lan, C.BLEND_ESRGAN, C.GRAIN_STD, int(sc["seed"]))
            out = C.WORK / "master" / p.relative_to(C.WORK / "hires")
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(out_arr).save(out, format="PNG")
            sc.update({"stage": "master", "upscaler": C.ESRGAN_WEIGHTS.name, "upscale_backend": args.backend,
                       "upscaler_sha256": common.sha256_file(C.ESRGAN_WEIGHTS) if C.ESRGAN_WEIGHTS.exists() else None,
                       "blend_esrgan": C.BLEND_ESRGAN, "grain_std": C.GRAIN_STD, "master_size": list(target)})
            common.write_json(common.sidecar(out), sc)
            ok += 1
            log.info("master %s -> %dx%d", p.stem, *target)
        except Exception as e:  # noqa: BLE001
            log.error("upscale failed for %s: %r", p.stem, e)
            bad += 1
    log.info("done: %d ok, %d failed", ok, bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
