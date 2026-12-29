# SCMR-AD

**Spatially Aware Memory Retrieval for Few-Shot Multimodal Industrial Anomaly Detection**

SCMR-AD detects and localizes defects from RGB and 3D data using one, two or four normal examples per category. It uses frozen DINOv2 features and requires no training on the target category.

[Setup](#setup) · [Quick start](#quick-start) · [Experiments](#full-experiments-and-ablations) · [Results](#results) · [Citation](#citation)

## Setup

Use Linux or WSL with an NVIDIA GPU. Run the commands from the repository root. We tested Python 3.10 and CUDA 12.6 on an RTX 4060 Ti with 8 GB of memory.

```bash
conda create -n scmr-ad python=3.10 pip -y
conda activate scmr-ad
python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.7.0 torchvision==0.22.0
python -m pip install xformers==0.0.30
python -m pip install -r requirements.txt
python -m pip check
```

Download [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) or [Eyecandies](https://eyecan-ai.github.io/eyecandies/download). Keep the [original directory layout](docs/release/DETAILED_USAGE.md#input-layouts) and adjust the paths below.

```bash
export DATA="$HOME/data/mvtec_3d"
export EYE="$HOME/data/eyecandies"
export HUB="$HOME/.cache/scmr-ad/dinov2-hub"
export RESULTS="$HOME/scmr-ad-results"
export OUT="$RESULTS/beta6"
mkdir -p "$RESULTS"
```

Follow the [DINOv2 setup](docs/release/BACKBONE.md#new-installation-linuxwsl) once to place the pinned source and ViT-B/14 weights in `$HUB`. Check all five hashes before running the examples.

## Quick start

Run a 1-shot example on all 110 test images in the bagel category.

```bash
python -B run.py --dataset mvtec3d --dataset-root "$DATA" --hub-dir "$HUB" \
  --categories bagel --shots 1 --seed 42 --device cuda:0 \
  --export-online-state --output "$RESULTS/bagel"
```

## Full experiments and ablations

Each command evaluates ten categories at 1, 2 and 4 shots. It reports all four stages (E0 → BBMA → UMR → CIR). CIR is the full method. The default replacement fraction is 0.20.

```bash
python -B run.py --dataset mvtec3d --dataset-root "$DATA" --hub-dir "$HUB" \
  --categories all --shots 1 2 4 --seed 42 --device cuda:0 \
  --export-online-state --output "$RESULTS/mvtec"
python -B run.py --dataset eyecandies --dataset-root "$EYE" --hub-dir "$HUB" \
  --categories all --shots 1 2 4 --seed 42 --device cuda:0 \
  --batch-id eye_full --output "$RESULTS/eye"
```

To resume, repeat the same command with `--resume`. Keep the same source version, paths and batch ID. Eyecandies also stores files under `release/experiments/eyecandies_main/`. Use fresh output paths for a new run.

| Task | Instructions |
|---|---|
| Six replacement fractions | [BBMA sensitivity](docs/beta/README.md#reproduce-from-raw-rgb-and-xyz) |
| Online inference and timing | [Single case](#online-inference) · [All 30 cases](verification/README.md#online-timing-for-all-30-cases) |
| Check reproduced results | [Compare predictions and tables](verification/README.md#compare-the-outputs) · [Offline tests](docs/release/VERIFICATION.md#local-checks) |

## Online inference

After the quick start, evaluate the saved bagel support state on raw RGB and XYZ inputs.

```bash
python -B online.py --dataset-root "$DATA" --hub-dir "$HUB" --device cuda:0 \
  --state-dir "$RESULTS/bagel/cases/bagel_k1_seed42/online_state" \
  --reference-case "$RESULTS/bagel/cases/bagel_k1_seed42" \
  --output "$RESULTS/bagel_online" --repeats 3 --warmup 2
```

## Results

Mean scores (%) over ten categories with the first K normal samples and seed 42.

| Dataset | Shot | I-AUROC | P-AUROC | AUPRO@30% |
|---|---:|---:|---:|---:|
| MVTec 3D-AD | 1 | 82.64 | 98.67 | 94.78 |
| MVTec 3D-AD | 2 | 85.65 | 98.77 | 95.22 |
| MVTec 3D-AD | 4 | 90.24 | 99.14 | 96.24 |
| Eyecandies | 1 | 80.14 | 97.42 | 89.76 |
| Eyecandies | 2 | 81.51 | 97.80 | 91.05 |
| Eyecandies | 4 | 84.04 | 98.13 | 92.33 |

[Per-category results](docs/reproduction/) · [Paper comparisons](docs/paper_results.md) · [Verification](docs/release/VERIFICATION.md)

## Citation

```bibtex
@unpublished{yang2026scmrad,
  author = {Yang, Xiao and Xu, Guanhua and Qin, Linhui and Wu, Jinxing and Liu, Wei and Wei, Jianan},
  title  = {{SCMR-AD}: Spatially Aware Memory Retrieval for Few-Shot Multimodal Industrial Anomaly Detection},
  year   = {2026},
  note   = {Unpublished manuscript}
}
```

See [CITATION.cff](CITATION.cff) for the software and manuscript metadata.

## License

[Academic Public License](LICENSE) for noncommercial use. See [third-party notices](release/THIRD_PARTY_NOTICES.md) and [dataset terms](docs/release/PROVENANCE.md#datasets).
