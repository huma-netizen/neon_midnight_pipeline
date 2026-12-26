"""Helpers shared by all stages."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import sys
from pathlib import Path
from typing import Iterator, Optional

import config as C

IMG_EXT = {".png", ".jpg", ".jpeg"}


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)
    return logging.getLogger(name)


def sidecar(img_path: Path) -> Path:
    return img_path.with_suffix(".json")


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def srgb_icc() -> bytes:
    from PIL import ImageCms
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def iter_images(stage_dir: Path, design: Optional[str] = None, device: Optional[str] = None) -> Iterator[Path]:
    """Yield images under stage_dir/<design>/<device>/ (or stage_dir/<device>/ for final)."""
    if not stage_dir.exists():
        return
    for p in sorted(stage_dir.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        parts = p.relative_to(stage_dir).parts
        if design and design not in parts:
            continue
        if device and device not in parts:
            continue
        yield p


def approved_stems() -> set:
    f = C.WORK / "approved.txt"
    if not f.exists():
        return set()
    return {ln.strip().split(".")[0] for ln in f.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")}


def load_sdxl(offload: bool = False, allow_cpu: bool = False):
    """Load Animagine XL 4.0 via diffusers. Returns (pipe, revision_sha, local_dir)."""
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available() and not allow_cpu:
        raise SystemExit("No CUDA GPU found. Use a cloud GPU, or pass --allow-cpu (minutes per image).")
    local = Path(snapshot_download(C.MODEL_ID, revision=C.MODEL_REVISION, allow_patterns=C.MODEL_ALLOW))
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = StableDiffusionXLPipeline.from_pretrained(local, torch_dtype=dtype, use_safetensors=True,
                                                     add_watermarker=False)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_vae_tiling()
    if torch.cuda.is_available():
        if offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    return pipe, local.name, local


def model_fingerprint(local_dir: Path, revision: str) -> dict:
    """sha256 of the UNet weights actually loaded (cached; hashing 5+ GB takes a minute)."""
    cache = C.WORK / "model_fingerprint.json"
    if cache.exists():
        d = read_json(cache)
        if d.get("revision") == revision:
            return d
    unet = sorted((local_dir / "unet").glob("*.safetensors"))
    if not unet:
        raise FileNotFoundError(f"no unet *.safetensors under {local_dir}")
    d = {"model_id": C.MODEL_ID, "revision": revision, "unet_file": unet[0].name,
         "unet_sha256": sha256_file(unet[0])}
    write_json(cache, d)
    return d
