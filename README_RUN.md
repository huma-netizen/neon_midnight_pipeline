# Neon Midnight pipeline - run order

```bash
# 0. one-time setup (GPU machine; install torch first from pytorch.org for your CUDA version)
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
curl -L -o models/RealESRGAN_x4plus_anime_6B.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
sha256sum models/RealESRGAN_x4plus_anime_6B.pth          # expect f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da
python tests/test_offline.py                              # 51 offline checks, no GPU needed
# edit config.py: SELLER_NAME, SUPPORT_EMAIL (package.py refuses CHANGE_ME), then pin MODEL_REVISION after step 1

# 1. smoke test, then full candidates (20 designs x 3 devices x 8)
python generate.py --design nm01 --n 4
python generate.py --design all --device all --n 8
# 2. filter + rank; look at work/reports/contact/*.jpg; edit work/approved.txt (one stem per line)
python quality_gate.py --stage raw --auto-approve-top 1
# 3-5. refine, upscale, crop
python hires.py          # add --offload if < 12 GB VRAM
python upscale.py
python crop_safe.py
# 6. final checks, then look at every file at 100% on real devices
python quality_gate.py --stage final
# 7-8. package + provenance
python package.py
python manifest.py --model-dir <HF snapshot dir printed as the revision by generate.py>
```
Stages never overwrite finished files; delete the file to redo it. All settings live in config.py / designs.py.
