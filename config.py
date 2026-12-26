"""Shared configuration. Edit values here, not inside the scripts.

Pipeline order (each stage reads the previous stage's folder under ./work):
  generate.py -> quality_gate.py --stage raw -> (human picks -> work/approved.txt)
  -> hires.py -> upscale.py -> crop_safe.py -> quality_gate.py --stage final
  -> package.py -> manifest.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
DIST = ROOT / "dist"
ASSETS = ROOT / "assets"
LICENSE_COPIES = ROOT / "compliance" / "licenses"   # saved copies of every model/LoRA license

# ---- Seller identity (package.py refuses to run while these are CHANGE_ME) --
SELLER_NAME = "Your Name or Store"          # was "CHANGE_ME"
SUPPORT_EMAIL = "you@example.com"           # was "CHANGE_ME"
YEAR = 2026

# ---- Pack identity ----------------------------------------------------------
PACK_SLUG = "NeonMidnight"
PACK_TITLE = "Neon Midnight: Cyberpunk Night City"

# ---- Model ------------------------------------------------------------------
MODEL_ID = "cagliostrolab/animagine-xl-4.0"
# Pin to a commit sha after your first download (generate.py logs it). "main" can change under you.
MODEL_REVISION = "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96"
MODEL_LICENSE_NAME = "CreativeML Open RAIL++-M"
# Only the diffusers folders (skips the multi-GB single-file checkpoints in the repo root).
MODEL_ALLOW = [
    "model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*",
    "tokenizer/*", "tokenizer_2/*", "unet/*", "vae/*",
]
STEPS = 28          # model card: 25-28, 28 recommended
CFG = 5.0           # model card: 4-7, 5 recommended
SAMPLER = "EulerAncestralDiscreteScheduler"   # model card: Euler a

# ---- Hires pass -------------------------------------------------------------
HIRES_SCALE = 1.5
HIRES_DENOISE = 0.40   # keep within 0.35-0.45; higher = more new detail but more drift

# ---- Upscale ----------------------------------------------------------------
ESRGAN_WEIGHTS = ROOT / "models" / "RealESRGAN_x4plus_anime_6B.pth"
ESRGAN_WEIGHTS_URL = ("https://github.com/xinntao/Real-ESRGAN/releases/download/"
                      "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth")
ESRGAN_TILE = 512
ESRGAN_TILE_PAD = 32
BLEND_ESRGAN = 0.70    # 70% ESRGAN / 30% Lanczos of the hires image
GRAIN_STD = 1.2        # luminance noise, in 8-bit levels, added BEFORE quantising (acts as dither)

# ---- Output encoding --------------------------------------------------------
JPEG_QUALITY = 95
JPEG_SUBSAMPLING = 0   # 0 = 4:4:4 (no chroma subsampling). Pillow's default is 4:2:0.


@dataclass(frozen=True)
class Fmt:
    name: str
    gen_w: int            # native generation size (SDXL-friendly bucket from the model card)
    gen_h: int
    final_w: int
    final_h: int
    # face/person placement rules, as fractions of the FINAL image
    face_y: tuple         # allowed vertical range for a face centre
    face_x: tuple         # allowed horizontal range for a face centre
    person_box: tuple     # (x0, y0, x1, y1) the whole person box must stay inside
    top_band: float       # fraction of height reserved as quiet zone (0 = none)
    bottom_band: float

    @property
    def hires_w(self) -> int:
        return int(round(self.gen_w * HIRES_SCALE / 8) * 8)

    @property
    def hires_h(self) -> int:
        return int(round(self.gen_h * HIRES_SCALE / 8) * 8)

    @property
    def master_w(self) -> int:   # hires x2 after ESRGAN
        return self.hires_w * 2

    @property
    def master_h(self) -> int:
        return self.hires_h * 2


FORMATS = {
    # Phone 19.5:9. Native 768x1344 (card-listed bucket), crop width to 1440:3120.
    # Clock/widgets cover roughly the top 30%; dock roughly the bottom 12% -> face goes BELOW the clock.
    "phone": Fmt("phone", 768, 1344, 1440, 3120,
                 face_y=(0.32, 0.62), face_x=(0.25, 0.75),
                 person_box=(0.04, 0.12, 0.96, 0.97), top_band=0.30, bottom_band=0.12),
    # Desktop 16:9. Native 1344x768 (card-listed), crop 12px of height.
    "desktop": Fmt("desktop", 1344, 768, 3840, 2160,
                   face_y=(0.20, 0.55), face_x=(0.15, 0.85),
                   person_box=(0.03, 0.04, 0.97, 0.97), top_band=0.0, bottom_band=0.0),
    # Tablet: square master so iPadOS/Android can crop for either orientation.
    # A 3:4 iPad view shows ~75% of the width, so subject must live in the central region.
    "tablet": Fmt("tablet", 1024, 1024, 3072, 3072,
                  face_y=(0.25, 0.60), face_x=(0.25, 0.75),
                  person_box=(0.13, 0.10, 0.87, 0.90), top_band=0.0, bottom_band=0.0),
}

# ---- Quality-gate thresholds (CALIBRATE on ~200 of your own images; see compliance checklist)
GATE = dict(
    aesthetic_min_percentile=0.60,   # anime_dbaesthetic percentile; 0.60 ~ "good" and above
    blur_ratio_min=0.40,             # Laplacian variance vs median of its design/device group
    nsfwjs_unsafe_max=0.15,          # P(porn)+P(hentai)+P(sexy) from nsfwjs
    anime_rating_unsafe_max=0.10,    # 1 - P(safe) from anime_rating
    text_conf_max=0.60,              # any text box at/above this confidence => fail
    max_faces=1,
    max_hands=2,
    max_people_figure=1,
    scenery_person_area_max=0.08,    # scenery designs: a person box larger than 8% of the image => fail
    dup_hamming_max=20,              # phash(16x16)=256 bits; <=20 differing bits => near-duplicate
    busy_ratio_max=1.30,             # quiet-band edge density vs whole-image edge density
    min_mean_luma=8.0,
    max_mean_luma=247.0,
)
