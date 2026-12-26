# Compliance checklist

## Before generating
- [ ] Save Animagine XL 4.0 license → compliance/licenses/animagine-xl-4.0_LICENSE.txt
- [ ] Save Real-ESRGAN license (BSD-3-Clause) → compliance/licenses/Real-ESRGAN_LICENSE.txt

## Pin the model (after first generate.py run)
- [ ] Copy the revision sha that generate.py logs into config.py → MODEL_REVISION
- [ ] Run once: python manifest.py --model-dir <snapshot dir>
      (writes work/model_fingerprint.json with the UNet sha256)

## Human review (what makes it a curated pack)
- [ ] quality_gate.py --stage raw --auto-approve-top 1
- [ ] Open every work/reports/contact/*.jpg — reject broken anatomy, stray text,
      NSFW drift, even if the gate passed. Edit work/approved.txt by hand.
- [ ] After crop_safe.py, view every final at 100% on a real phone/desktop/tablet.
- [ ] Log your review in compliance/review_notes.md.

## Before packaging
- [ ] SELLER_NAME + SUPPORT_EMAIL set in config.py
- [ ] python quality_gate.py --stage final exits 0
- [ ] python package.py → 3 ZIPs + SHA256SUMS.txt
- [ ] python manifest.py → dist/internal/manifest.{csv,json}  (keep PRIVATE)