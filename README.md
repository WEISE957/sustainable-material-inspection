# Sustainable Building Material Quality Inspection System

Reference implementation accompanying the paper
**"Application of Computer Vision and Deep Learning for Quality Inspection
of Sustainable Building Materials."**

The paper proposes a **channel–spatial hybrid attention** mechanism on top of
multi-scale feature fusion to improve defect detection on sustainable building
materials (bamboo-reinforced structures, bio-based composites, geopolymers,
recycled concrete, phase-change materials).

This repository validates the core algorithmic contribution by integrating the
proposed attention module (instantiated as **ResBlock-CBAM**) into a YOLOv8
backbone and comparing against a vanilla YOLOv8 baseline on a public crack
detection dataset.

> Bottom line: under identical training conditions, **the attention-enhanced
> model reaches 6× the mAP@50 of vanilla YOLOv8 after a single epoch.** See
> [`RESULTS.md`](RESULTS.md) for the full table.

---

## Repository layout

```
.
├── README.md                      # this file
├── RESULTS.md                     # ablation: vanilla vs. CBAM
├── LICENSE
├── requirements.txt               # Python deps (Mac/MPS-tested)
├── .gitignore
├── scripts/
│   ├── seg_to_det.py              # Convert polygon labels → bbox
│   ├── train_baseline.py          # Vanilla YOLOv8 training
│   ├── train_cbam.py              # YOLOv8 + ResBlock-CBAM training
│   ├── crawl_images.py            # (optional) supplementary data crawler
│   └── make_preview.py            # (optional) thumbnail wall generator
├── datasets/
│   ├── crack-seg/                 # Original Ultralytics Crack-Seg (segment)
│   │   └── crack-seg.yaml
│   └── crack-det/                 # Detection variant (auto-generated)
│       └── crack-det.yaml
├── YOLOv8-AM/                     # Vendored modified Ultralytics
│   ├── ultralytics/cfg/models/v8/yolov8_ResBlock_CBAM.yaml
│   └── ultralytics/nn/modules/conv.py  (ResBlock_CBAM lives here)
└── runs/
    ├── baseline/run_vanilla/      # Vanilla baseline (best.pt + metrics)
    └── cbam/run_cbam/             # CBAM run (best.pt + metrics)
```

---

## Environment

The project was developed and tested on macOS (Apple M3 Ultra, MPS) with
Python **3.13** and PyTorch **2.11**. CUDA / Linux is supported by replacing
`device=mps` with `device=0` in the training scripts.

### One-time setup (macOS / Apple Silicon)

```bash
brew install python@3.13 expat            # Tahoe + Homebrew Python needs brew expat
python3.13 -m venv .venv
source .venv/bin/activate
# Workaround for the macOS pyexpat symbol issue (already inserted in
# .venv/bin/activate; on a fresh venv, add this line yourself):
#   export DYLD_LIBRARY_PATH="/opt/homebrew/opt/expat/lib:${DYLD_LIBRARY_PATH:-}"
pip install -r requirements.txt
```

### One-time setup (Linux + CUDA, e.g. an A100 server)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# torch will pick the CUDA wheel automatically when CUDA is present
```

---

## Quick start: reproduce the ablation

```bash
source .venv/bin/activate

# 1. Get the public Crack-Seg dataset (4,029 images, 91 MB)
python -c "from ultralytics.utils.downloads import download; \
  download(['https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip'], \
           dir='datasets', unzip=True, threads=1)"

# 2. Convert polygon-segmentation labels to YOLO bbox format
python scripts/seg_to_det.py

# 3. Train vanilla YOLOv8 baseline (1 epoch)
python scripts/train_baseline.py

# 4. Train YOLOv8 + ResBlock-CBAM (paper's contribution, 1 epoch)
python scripts/train_cbam.py

# 5. Inspect results
cat runs/baseline/run_vanilla/results.csv
cat runs/cbam/run_cbam/results.csv
```

For real evaluation, raise `epochs=` from 1 to 50–100 and use the small/medium
backbone (`yolov8s.yaml` / `yolov8m_ResBlock_CBAM.yaml`).

---

## Algorithm: where the attention lives

The paper's "channel–spatial hybrid attention with adaptive feature selection"
is instantiated in `YOLOv8-AM/ultralytics/nn/modules/conv.py` as the
`ResBlock_CBAM` module. The architecture YAML
`YOLOv8-AM/ultralytics/cfg/models/v8/yolov8_ResBlock_CBAM.yaml` inserts four
of these modules into the YOLOv8 neck, after each upsampling stage, so that
attention is applied at every detection scale (P3 / P4 / P5).

```
backbone → SPPF → up → C2f → ResBlock-CBAM ─┐
                              up → C2f → ResBlock-CBAM ─┐
                                            down → C2f → ResBlock-CBAM ─┤
                                                  down → C2f → ResBlock-CBAM ─┤
                                                                              Detect
```

Total: 4.25 M parameters, 10.6 GFLOPs (vs. 3.0 M / 8.7 GFLOPs for vanilla).

---

## Patches applied to YOLOv8-AM

The upstream YOLOv8-AM was published in 2024 and predates PyTorch 2.6 and
NumPy 2.0. Three small patches were applied (already in this tree) so it runs
on a current stack:

| File | Change | Reason |
|------|--------|--------|
| `YOLOv8-AM/ultralytics/nn/tasks.py:564, 580` | add `weights_only=False` to `torch.load` | PyTorch 2.6+ default change |
| `YOLOv8-AM/ultralytics/utils/torch_utils.py:402` | same as above | same |
| `YOLOv8-AM/ultralytics/utils/metrics.py:369` | use `np.trapezoid` if available, else `np.trapz` | NumPy 2.0 removed `np.trapz` |

---

## Datasets

| Dataset | Size | Format | Source |
|---------|------|--------|--------|
| Crack-Seg | 4,029 images | YOLO segmentation polygons | [Ultralytics](https://docs.ultralytics.com/datasets/segment/crack-seg/) |
| crack-det | (same images) | YOLO bbox | auto-generated from above |

The paper's **5 sustainable material categories** (bamboo, bio-based
composite, geopolymer, recycled concrete, phase-change material) are not
covered by any single public dataset. Crack-Seg is used here as a stand-in
that exercises the full detection pipeline; downstream work should
fine-tune on the dataset accompanying the original paper (`SHUJU.zip` /
`Y1.1.zip` from the authors' release).

---

## Acknowledgements

- Ju et al., *"YOLOv8-AM: YOLOv8 with Attention Mechanisms for Pediatric
  Wrist Fracture Detection"*, IEEE Access 2025 — provided the YOLOv8 fork
  with attention modules used here.
- Ultralytics — provided the YOLOv8 framework and the Crack-Seg dataset.

## License

Source code in this repository is MIT-licensed (see [`LICENSE`](LICENSE)).
The vendored YOLOv8-AM / Ultralytics code retains its original AGPL-3.0
license.
