#!/usr/bin/env python3
"""Stage 7: validate finals, then build one ZIP per device.

  python package.py [--allow-partial]
Output (dist/):
  NeonMidnight_Phone.zip   -> NeonMidnight_Phone_1440x3120/{LICENSE.txt, INSTALL_GUIDE.txt[, .pdf], wallpapers/*.jpg}
  NeonMidnight_Desktop.zip -> NeonMidnight_Desktop_3840x2160/...
  NeonMidnight_Tablet.zip  -> NeonMidnight_Tablet_3072x3072/...
  SHA256SUMS.txt
Refuses to run while SELLER_NAME / SUPPORT_EMAIL in config.py are still CHANGE_ME.
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

from PIL import Image, JpegImagePlugin

import config as C
import common
from designs import DESIGNS, final_filename

log = common.setup_logging("package")


def render(template: str, device: str | None = None) -> str:
    model_line = f"Animagine XL 4.0, {C.MODEL_LICENSE_NAME} license; upscaling with Real-ESRGAN"
    return (template.replace("{{PACK_TITLE}}", C.PACK_TITLE).replace("{{YEAR}}", str(C.YEAR))
            .replace("{{SELLER}}", C.SELLER_NAME).replace("{{EMAIL}}", C.SUPPORT_EMAIL)
            .replace("{{MODEL_LINE}}", model_line))


def validate(device: str, allow_partial: bool) -> list[Path]:
    fmt = C.FORMATS[device]
    expected = {final_filename(d, device) for d in DESIGNS}
    found = {p.name: p for p in (C.WORK / "final" / device).glob("*.jpg")}
    missing = sorted(expected - set(found))
    extra = sorted(set(found) - expected)
    if missing and not allow_partial:
        raise SystemExit(f"[{device}] missing {len(missing)} files, e.g. {missing[:3]} (use --allow-partial)")
    if extra:
        log.warning("[%s] ignoring unexpected files: %s", device, extra)
    good = []
    for name in sorted(expected & set(found)):
        p = found[name]
        with Image.open(p) as im:
            if im.format != "JPEG" or im.size != (fmt.final_w, fmt.final_h):
                raise SystemExit(f"{name}: expected JPEG {fmt.final_w}x{fmt.final_h}, got {im.format} {im.size}")
            if JpegImagePlugin.get_sampling(im) != 0:
                raise SystemExit(f"{name}: chroma subsampling is not 4:4:4")
            if not im.info.get("icc_profile"):
                raise SystemExit(f"{name}: no embedded ICC profile")
        if not re.fullmatch(rf"{C.PACK_SLUG}_\d{{2}}_[a-z0-9-]+_{device}_{fmt.final_w}x{fmt.final_h}\.jpg", name):
            raise SystemExit(f"{name}: filename does not follow the convention")
        good.append(p)
    return good


def install_pdf(text: str, out: Path) -> bool:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError:
        return False
    c = canvas.Canvas(str(out), pagesize=A4)
    w, h = A4
    y = h - 40
    c.setFont("Helvetica-Bold", 12)
    for i, line in enumerate(text.splitlines()):
        if i == 1:
            c.setFont("Helvetica", 8.2)
        if y < 30:
            c.showPage()
            c.setFont("Helvetica", 8.2)
            y = h - 40
        c.drawString(36, y, line[:120])
        y -= 11 if i else 16
    c.save()
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    if "CHANGE_ME" in (C.SELLER_NAME, C.SUPPORT_EMAIL):
        raise SystemExit("Set SELLER_NAME and SUPPORT_EMAIL in config.py first.")
    lic = render((C.ASSETS / "LICENSE_TEMPLATE.txt").read_text(encoding="utf-8"))
    guide = render((C.ASSETS / "INSTALL_GUIDE.txt").read_text(encoding="utf-8"))
    C.DIST.mkdir(parents=True, exist_ok=True)
    sums = []
    for device, fmt in C.FORMATS.items():
        files = validate(device, args.allow_partial)
        root = f"{C.PACK_SLUG}_{device.capitalize()}_{fmt.final_w}x{fmt.final_h}"
        zpath = C.DIST / f"{C.PACK_SLUG}_{device.capitalize()}.zip"
        pdf = C.DIST / f"_{device}_guide.pdf"
        has_pdf = install_pdf(guide, pdf)
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr(zipfile.ZipInfo(f"{root}/LICENSE.txt"), lic, compress_type=zipfile.ZIP_DEFLATED)
            z.writestr(zipfile.ZipInfo(f"{root}/INSTALL_GUIDE.txt"), guide, compress_type=zipfile.ZIP_DEFLATED)
            if has_pdf:
                z.write(pdf, f"{root}/INSTALL_GUIDE.pdf", compress_type=zipfile.ZIP_DEFLATED)
            for p in files:
                z.write(p, f"{root}/wallpapers/{p.name}", compress_type=zipfile.ZIP_STORED)  # JPEG won't compress
        if has_pdf:
            pdf.unlink()
        mb = zpath.stat().st_size / 1e6
        sums.append(f"{common.sha256_file(zpath)}  {zpath.name}")
        log.info("%s: %d images, %.0f MB%s", zpath.name, len(files), mb,
                 "  (check Gumroad's current per-file size limit)" if mb > 500 else "")
    (C.DIST / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
