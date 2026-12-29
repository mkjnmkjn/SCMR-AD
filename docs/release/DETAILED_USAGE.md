# Reproducing SCMR-AD

Start with the [setup and quick start](../../README.md#setup) and [DINOv2 integrity checks](BACKBONE.md). Commands use Bash from the unpacked root. The source tree provides the core modules, command line tools, static configuration and evaluation resources. The scripts add the local package directories to the import path. Avoid an unrelated `PYTHONPATH`. Use the complete source archive for the benchmark tools.

## Input layouts

Point `DATA` and `EYE` at the directories containing category folders. Keep the original file names and pairings.

```text
$DATA/
  bagel/
    train/good/rgb/000.png
    train/good/xyz/000.tiff
    test/<defect>/rgb/<id>.png
    test/<defect>/xyz/<id>.tiff
    test/<defect>/gt/<id>.png

$EYE/
  ChocolateCookie/
    train/data/000_image_4.png
    train/data/000_depth.png
    train/data/000_info_depth.yaml
    train/data/000_metadata.yaml
    train/data/000_pose.txt
    test_public/data/00_image_4.png
    test_public/data/00_depth.png
    test_public/data/00_info_depth.yaml
    test_public/data/00_metadata.yaml
    test_public/data/00_pose.txt
    test_public/data/00_mask.png
```

MVTec needs the original RGB and XYZ pairs, plus the native ground-truth files for all test splits, including `good`. Leave the provider files unchanged. The runner derives the depth representation from XYZ.

Keep the complete Eyecandies category folders. This example shows one support and one test item. Preparation materializes `000`–`003` from `train/data` even for a 1-shot run. The benchmark selects the first K of those normal supports for each K. The public test split uses `00`–`49` and RGB view `image_4`. The geometry adapter uses the pose file. Evaluation reads the native 512 × 512 `<id>_mask.png`. The metadata label identifies each test record during preparation. The fitted memory and calibration use the normal supports. The scorer freezes predictions before reading the evaluation masks.

See [data sources and credits](PROVENANCE.md#datasets) for the download links and usage terms.

### Optional preparation

```bash
python -B prepare_dataset.py --dataset mvtec3d --dataset-root "$DATA" \
  --output "$RESULTS/mvtec_layout.json"
python -B prepare_dataset.py --dataset eyecandies --dataset-root "$EYE" \
  --hub-dir "$HUB" --output "$RESULTS/eye_layout.json"
```

The MVTec check hashes the first four normal files and their paired XYZ data per category, all queries and native GT. It validates layout without running the encoder. It is separate from 1-shot support selection. Eyecandies preparation builds the image_4 views and validates the input contract. It writes generated views and reports under `release/experiments/eyecandies_main/` even if the receipt goes elsewhere. Use a writable working copy and exclude generated experiments from any source snapshot.

## Benchmark and progressive ablation

The two [full commands](../../README.md#full-experiments-and-ablations) use First-K selection independently for each shot count. The primary interface is the root `run.py`. It dispatches to the MVTec runtime or the Eyecandies raw-data driver. Both report four cumulative stages. The following is the MVTec 3D-AD 1-shot comparison in manuscript Table 4, in percent.

| Stage | I-AUROC | P-AUROC | AUPRO@30% |
|---|---:|---:|---:|
| E0 | 81.22 | 96.45 | 91.21 |
| BBMA | 76.07 | 98.62 | 94.59 |
| UMR | 76.59 | 98.67 | 94.78 |
| CIR | 82.64 | 98.67 | 94.78 |

- E0 uses independent core memories and separate support-fitted calibrators. The historical Eyecandies CSV calls this stage IDR.
- Adding BBMA uses the original RGB memory in the core and the augmented memory in the ring. The fixed budget constrains the final enhanced bank. This ablation retains both RGB banks and extends image pooling over the ring.
- UMR uses one augmented RGB bank across the core and ring. CIR changes the image readout to core-only pooling and retains the same localization map.
- The [β experiment](../beta/README.md) holds UMR and CIR active throughout to isolate memory composition from query extent.

MVTec uses the [224 × 224 paper evaluator](../../release/src/scmr_ad/evaluation/paper224.py). The alternative native-resolution evaluator and the older declaration in `release/src/scmr_ad/resources/protocol.json` remain part of the signed package. The matching legacy declaration at `release/configs/mvtec3d_firstk_seed42.json` is retained for JSON configuration compatibility. The active runner selects `SCMR_MVTEC3D_224_CFM99_V1` explicitly. Never substitute the diagnostic map-maximum I-AUROC for the method's own image score. Eyecandies uses its 512 × 512 public-test protocol. Both report sampled AUPRO at 30%, 10%, 5% and 1% FPR.

### Outputs and recovery

Inspect `metrics_all.csv` for case rows and `macro_by_shot_stage.csv` for equal-category means. Compare like-for-like with the [MVTec category CSV](../reproduction/mvtec3d_metrics_all.csv), [MVTec means](../reproduction/mvtec3d_macro_by_shot_stage.csv), [Eyecandies category CSV](../reproduction/eyecandies_metrics_all.csv) and [Eyecandies means](../reproduction/eyecandies_macro_by_shot_stage.csv). For a full main benchmark expect ten categories, three shot counts and four stages per dataset. Check the category count before using any partial mean.

Repeat an interrupted command with `--resume` and identical arguments. Each MVTec case has its own capture, prediction and evaluation receipts. A finished case can validate against the retained bundle and manifest after normal cleanup. By default, validated MVTec cases release temporary capture and cache payloads. `--keep-intermediates` preserves those files for inspection. An existing incompatible run requires another output directory.

For Eyecandies choose a stable `--batch-id` of up to 48 letters, digits or underscores. A preflight example uses a distinct batch name and directory.

```bash
python -B run.py --dataset eyecandies --dataset-root "$EYE" --hub-dir "$HUB" \
  --categories ChocolateCookie --shots 1 --batch-id eye_check \
  --output "$RESULTS/eye_check" --preflight-only
```

The Eyecandies runner retains materialized views and paired bundles. Its compact storage path verifies completed cases before clearing rebuildable geometry, feature shards and caches. Resume with the original batch ID and directory. An incomplete capture without a valid status receipt can require a fresh run. Use `--batch-id` and `--preflight-only` only with Eyecandies. Among the two main dataset commands, MVTec alone accepts `--export-online-state` and `--host-mount`. The independent `run_beta.py` command also accepts `--host-mount`.

To compare measured rows, recompute the metrics from raw masks or measure all 30 online cases, use the [verification commands](../../verification/README.md). Supply `--export-online-state` during the full MVTec run if you plan to measure latency.

## Online timing

The [online command](../../README.md#online-inference) uses support-only banks, calibrators and geometry statistics exported during the MVTec benchmark. The export workflow also processes the test split for its separate benchmark. The online predictor computes query features directly from each raw RGB/XYZ pair. It covers MVTec test pairs. The optional `--reference-case` checks CIR and UMR scores and pixel maps against a completed case.

The predictor writes `online_predictions.npz`, `timing.csv` and `summary.json`. The interval `raw_to_prediction_ms` spans raw input loading through image and pixel output. It excludes initialization, support construction, calibration, warm-up, evaluation and file writing.

| Shot | Mean ms | P50 ms | P95 ms | Serial FPS | Peak allocated MiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 215.96 | 209.97 | 269.10 | 4.63 | 958.10 |
| 2 | 234.36 | 216.95 | 320.39 | 4.27 | 958.10 |
| 4 | 281.98 | 246.66 | 432.33 | 3.55 | 958.10 |

The original Table 5 measurements used an RTX 4060 Ti, batch size one, 1,197 images and three full passes per shot size. The peak PyTorch allocation excludes host memory. Compare repeated timings with the [three original and repeated series](../reproduction/online_by_shot.csv). For timing, `paper` selects the full-pass loop and `zip` selects the per-image loop.

### Original stage breakdown in milliseconds

The rows below give the displayed components of manuscript Figure 6. They provide the numerical breakdown without reproducing the illustration.

| Shot | Input and RGB preparation | Geometry preparation | RGB encoder | Depth and normal encoder | Alignment | Retrieval and scoring | Sum of displayed stages | End-to-end mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.2 | 36.8 | 25.0 | 90.2 | 19.9 | 26.6 | 215.7 | 215.96 |
| 2 | 14.1 | 36.4 | 25.0 | 90.0 | 19.1 | 49.4 | 234.0 | 234.36 |
| 4 | 13.8 | 36.2 | 24.9 | 89.8 | 18.9 | 98.1 | 281.7 | 281.98 |

The end-to-end interval includes time outside the named stages. Rounding each displayed stage to one decimal also affects the sum. Use Table 5 for total latency. The sensitivity experiment reuses query features and includes evaluation time, so its wall time cannot estimate online performance.
