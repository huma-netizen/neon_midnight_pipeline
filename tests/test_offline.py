#!/usr/bin/env python3
"""Offline checks - no GPU, no network, no model download.

    python tests/test_offline.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as C
import common
from designs import BY_ID, DESIGNS, NEGATIVE, QUALITY, PACK_STYLE, build_prompt, final_filename

_passed = _failed = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  ok   {name}")
    else:
        _failed += 1
        print(f"  FAIL {name}  {detail}")


def test_designs():
    print("designs")
    check("20 designs", len(DESIGNS) == 20, f"got {len(DESIGNS)}")
    check("unique ids", len({d.id for d in DESIGNS}) == 20)
    check("unique slugs", len({d.slug for d in DESIGNS}) == 20)
    check("ids nm01..nm20", {d.id for d in DESIGNS} == {f"nm{i:02d}" for i in range(1, 21)})
    check("BY_ID matches", set(BY_ID) == {d.id for d in DESIGNS})
    check("all subjects valid", all(d.subject in ("none", "figure") for d in DESIGNS))
    for d in DESIGNS:
        check(f"{d.id} slug lowercase", d.slug == d.slug.lower() and " " not in d.slug)
        check(f"{d.id} has safe tag", "safe" in d.tags)
    figures = [d for d in DESIGNS if d.subject == "figure"]
    check("some figure designs", len(figures) >= 3)
    check("figure designs have person tag",
          all(any(t in d.tags for t in ("1boy", "1girl", "1other")) for d in figures))
    sceneries = [d for d in DESIGNS if d.subject == "none"]
    check("scenery designs have no humans tag",
          all("no humans" in d.tags for d in sceneries))


def test_prompts():
    print("prompts")
    for d in DESIGNS:
        for dev in C.FORMATS:
            p = build_prompt(d, dev)
            check(f"{d.id}/{dev} quality", QUALITY in p)
            check(f"{d.id}/{dev} pack style", PACK_STYLE in p)
            check(f"{d.id}/{dev} safe", "safe" in p)
    check("negative nsfw", "nsfw" in NEGATIVE)
    check("negative text", "text" in NEGATIVE)
    check("negative watermark", "watermark" in NEGATIVE)


def test_formats():
    print("formats")
    check("three devices", set(C.FORMATS) == {"phone", "desktop", "tablet"})
    for name, f in C.FORMATS.items():
        check(f"{name} gen multiple of 8", f.gen_w % 8 == 0 and f.gen_h % 8 == 0)
        check(f"{name} hires multiple of 8", f.hires_w % 8 == 0 and f.hires_h % 8 == 0)
        check(f"{name} master 2x hires", f.master_w == f.hires_w * 2 and f.master_h == f.hires_h * 2)
        check(f"{name} face_y valid", 0 <= f.face_y[0] < f.face_y[1] <= 1)
        check(f"{name} face_x valid", 0 <= f.face_x[0] < f.face_x[1] <= 1)
        px0, py0, px1, py1 = f.person_box
        check(f"{name} person_box valid", 0 <= px0 < px1 <= 1 and 0 <= py0 < py1 <= 1)
    pf = C.FORMATS["phone"]
    check("phone face below top band", pf.face_y[0] >= pf.top_band - 0.05)
    check("phone quiet bands", pf.top_band > 0 and pf.bottom_band > 0)
    df = C.FORMATS["desktop"]
    check("desktop 16:9", abs(df.final_w / df.final_h - 16 / 9) < 0.01)
    tf = C.FORMATS["tablet"]
    check("tablet square", tf.final_w == tf.final_h)


def test_gate_config():
    print("gate config")
    g = C.GATE
    check("aesthetic in (0,1)", 0 < g["aesthetic_min_percentile"] < 1)
    check("nsfw max in (0,1)", 0 < g["nsfwjs_unsafe_max"] < 1)
    check("anime rating in (0,1)", 0 < g["anime_rating_unsafe_max"] < 1)
    check("text conf in (0,1)", 0 < g["text_conf_max"] < 1)
    check("dup hamming", 0 < g["dup_hamming_max"] < 256)
    check("busy ratio > 1", g["busy_ratio_max"] > 1.0)
    check("luma bounds", 0 <= g["min_mean_luma"] < g["max_mean_luma"] <= 255)


def test_filenames():
    print("filenames")
    for d in DESIGNS:
        for dev in C.FORMATS:
            fn = final_filename(d, dev)
            f = C.FORMATS[dev]
            check(f"{d.id}/{dev} slug prefix", fn.startswith(C.PACK_SLUG + "_"))
            check(f"{d.id}/{dev} device in name", f"_{dev}_" in fn)
            check(f"{d.id}/{dev} size in name", f"{f.final_w}x{f.final_h}" in fn)
            check(f"{d.id}/{dev} .jpg", fn.endswith(".jpg"))


def test_config_sanity():
    print("config")
    check("HIRES_DENOISE in band", 0.35 <= C.HIRES_DENOISE <= 0.45)
    check("HIRES_SCALE > 1", C.HIRES_SCALE > 1.0)
    check("BLEND_ESRGAN in (0,1)", 0 < C.BLEND_ESRGAN < 1)
    check("JPEG quality high", C.JPEG_QUALITY >= 90)
    check("JPEG 4:4:4", C.JPEG_SUBSAMPLING == 0)
    check("sampler Euler a", "EulerAncestral" in C.SAMPLER)
    check("CFG in range", 4 <= C.CFG <= 7)
    check("STEPS in range", 25 <= C.STEPS <= 28)
    check("ESRGAN anime 6B url", "anime_6B" in C.ESRGAN_WEIGHTS_URL)
    check("PACK_SLUG no spaces", " " not in C.PACK_SLUG)


def test_model_config():
    print("model config")
    check("MODEL_ID animagine", "animagine" in C.MODEL_ID)
    check("allow unet", "unet/*" in C.MODEL_ALLOW)
    check("allow vae", "vae/*" in C.MODEL_ALLOW)
    check("allow both text encoders",
          "text_encoder/*" in C.MODEL_ALLOW and "text_encoder_2/*" in C.MODEL_ALLOW)


def test_common_helpers(tmp: Path):
    print("common helpers")
    p = tmp / "t.json"
    common.write_json(p, {"a": 1, "b": [2, 3]})
    check("write/read json", common.read_json(p) == {"a": 1, "b": [2, 3]})
    check("no .tmp left", not p.with_suffix(".json.tmp").exists())
    check("sidecar png", common.sidecar(Path("x/a.png")) == Path("x/a.json"))
    check("sidecar jpg", common.sidecar(Path("x/a.jpg")) == Path("x/a.json"))
    e = tmp / "empty.bin"
    e.write_bytes(b"")
    check("sha256 empty", common.sha256_file(e) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    k = tmp / "hello.bin"
    k.write_bytes(b"hello")
    check("sha256 hello", common.sha256_file(k) ==
          "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")
    d = tmp / "imgs" / "nm01" / "phone"
    d.mkdir(parents=True)
    (d / "a.png").write_bytes(b"x")
    (d / "b.jpg").write_bytes(b"x")
    (d / "c.txt").write_bytes(b"x")
    check("iter_images 2", len(list(common.iter_images(tmp / "imgs"))) == 2)
    check("iter_images device", len(list(common.iter_images(tmp / "imgs", device="phone"))) == 2)
    check("iter_images design", len(list(common.iter_images(tmp / "imgs", design="nm01"))) == 2)
    check("iter_images miss", list(common.iter_images(tmp / "imgs", design="nm99")) == [])


def main() -> int:
    print(f"running offline checks (root={ROOT})")
    test_designs()
    test_prompts()
    test_formats()
    test_gate_config()
    test_filenames()
    test_config_sanity()
    test_model_config()
    with tempfile.TemporaryDirectory() as td:
        test_common_helpers(Path(td))
    print(f"\n{_passed} passed, {_failed} failed")
    return 0 if _failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())