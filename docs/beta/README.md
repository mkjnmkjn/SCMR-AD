# BBMA replacement fraction

The experiment isolates the composition of a fixed-size normal RGB memory. It changes only β and always reports the full SCMR-AD image readout (CIR). All six levels use the same ten MVTec 3D-AD categories, the first normal training example in each and the same 1,197 test images.

## Reproduce from raw RGB and XYZ

Use the [setup instructions](../../README.md#setup) to set `DATA`, `HUB` and `OUT`. Run from the source root. Select an empty output path outside the source, data and Hub trees. No prior feature bundles or benchmark predictions are needed.

```bash
python -B run_beta.py \
  --dataset-root "$DATA" --hub-dir "$HUB" --output "$OUT" \
  --device cuda:0 --betas 0.00 0.05 0.10 0.15 0.20 0.24
```

Omitting `--betas` selects exactly this ordered grid. Any other grid is rejected. The runner processes categories serially, beginning with bagel. It first runs the [original entry point](../../run.py) for each category with intermediates retained. For bagel it also tests the original resume path. The current capture is then used for the six independent RGB searches.

The raw-data study used [release/tools/run_beta_sensitivity.py](../../release/tools/run_beta_sensitivity.py) directly with the same options. The [release launcher](../../run_beta.py) imports this unchanged driver, verifies its file digests and handles recovery if the default worker finished just before its parent stopped. It delegates calculation, checkpoints and evaluation to the measured code.

## Observations

Category macro averages in percent. Each macro is computed before rounding. **0.20** was fixed for the main experiments in advance.

| β | I-AUROC | P-AUROC | AUPRO@30% | AUPRO@10% | AUPRO@5% | AUPRO@1% |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 81.22 | 97.57 | 90.94 | 76.29 | 62.56 | 26.35 |
| 0.05 | 81.58 | 98.36 | 93.66 | 83.49 | 72.66 | 32.90 |
| 0.10 | 82.10 | 98.56 | 94.38 | 85.36 | 75.31 | 34.99 |
| 0.15 | 82.40 | 98.65 | 94.73 | 86.13 | 76.27 | 35.57 |
| **0.20** | 82.64 | 98.67 | 94.78 | 86.27 | 76.54 | 35.83 |
| 0.24 | 82.95 | 98.70 | 94.88 | 86.58 | 77.02 | 36.20 |

Using the displayed values, moving from 0.00 to 0.05 raised I-AUROC, P-AUROC and AUPRO@30% by 0.36, 0.79 and 2.72 percentage points. At 0.20 the corresponding gains over zero were 1.42, 1.10 and 3.84 points. Both localization metrics improved in all ten categories. I-AUROC improved in eight and fell for potato and rope.

Across 0.15, 0.20 and 0.24, the three displayed ranges were 0.55, 0.05 and 0.15 points. All six macro metrics were highest at 0.24 within the tested grid. Relative to 0.20, image AUROC rose in four categories, tied in one and fell in five. This comparison uses one deterministic support set. It does not establish statistical significance or an optimum for another support set, shot count or dataset.

## Controlled protocol

| Component | Fixed choice |
|---|---|
| Support | First-K, 1-shot, `train/good/rgb/000.png` and paired XYZ, seed 42, sample seed 0 |
| Views | 0°, 90°, 180°, 270° of the same normal object |
| Encoder | Frozen DINOv2 ViT-B/14, Transformer block 9 (one-based) |
| Spatial grid | 448² RGB and 560² geometry inputs, aligned to 32 × 32 |
| Ring | One eight-connected dilation outside the common core, restricted to valid RGB features |
| Calibration | Original four spatial holdouts, support only. Geometry memory, calibrators and query order remain fixed within a category |
| Readout | UMR pixel map, CIR image score. Pool the largest `max(1, ceil(0.02 n))` core distances for the image branch |
| Evaluation | `SCMR_MVTEC3D_224_CFM99_V1` with 99 thresholds and FPR limits 30%, 10%, 5%, 1% |

Let `N` be the original number of core RGB rows and `M` the number of valid ring candidates. The [scorer](../../release/tools/beta_scoring.py) requests `r = int(round(N * beta))` using Python rounding. The seed comes from the first eight bytes of SHA-256 over `G521_M2F_V1|{category}|1|42|0`, interpreted as a little-endian unsigned integer. The same NumPy generator sequence permutes the core first and ring second. At each level it takes the first `N-r` core rows and the first `r` ring rows without replacement, concatenates in that order and applies the original float32 row normalization. Each enhanced memory has exactly `N` rows.

A request with `r > M` stops with `INSUFFICIENT_RING`. Cookie had the smallest ratio, 352/1,424 (24.72%). At 0.24 it needed 342 rows and retained 1,082 core rows. This is the highest common setting in increments of 0.01 for the measured support. The endpoint was chosen from capacity before observing test performance.

At zero replacement all core rows are kept. RGB queries still search the core and ring, and the ring contributes half-weight RGB evidence to the pixel map. CIR pools only core locations for the image score. The original E0 baseline omits the ring response, so its localization metrics answer a different question.

The scorer prepares a case from its actual strict-K bundle and raw-capture manifest. The original runner evaluates its own default independently. For the sensitivity branch, all six predictions are saved and hashed before its evaluator opens the native masks. Folder labels occur in the dataset inventory and pairing metadata. The score path uses image IDs, features and spatial masks without fitting to labels or GT. Historical scores enter only the final comparison.

Predictions are resized from 32 × 32 to 224 × 224 by bilinear interpolation with `align_corners=False`. Native GT is binarized at values greater than zero before nearest-neighbor resizing. The [paper evaluator](../../release/src/scmr_ad/evaluation/paper224.py) uses the CIR scalar for I-AUROC. The [CFM99 adapter](../../release/src/scmr_ad/evaluation/cfm99.py) receives the same pixel maps as UMR. Compute all six percentages within each category, then take an unweighted arithmetic mean across the ten categories.

## Resume and inspect

```bash
python -B run_beta.py \
  --dataset-root "$DATA" --hub-dir "$HUB" --output "$OUT" \
  --device cuda:0 --betas 0.00 0.05 0.10 0.15 0.20 0.24 --resume
```

The runner holds an output lock, writes predictions and receipts atomically, and rechecks the configuration, source hashes, raw input inventory, feature receipts and frozen files. It reuses validated prediction and evaluation records. An incomplete feature capture may need to restart at the capture stage. Do not modify receipt files to force a restart. Use a new directory after changing the inputs, calculation code, environment or fixed settings.

Keep all paths unchanged across retries. If a completed default worker has a pending parent summary, the launcher checks the run and raw inputs, invokes the original `run.py --resume` for that category, and verifies that its prediction files, metrics and receipts stayed byte-identical. The regular six-level driver then resumes. A mismatch stops the run. Logs are in `default.log` and `progress.jsonl`.

- `progress.json` and `progress.jsonl` show the current stage and event history. Counts reset for each invocation. `partial_by_category.csv` is provisional.
- `default/` contains the original four-stage results. `levels/<category>/<beta>/` holds each frozen NPZ, its receipt and evaluation. UMR and CIR refer to the same stored map.
- `summary.json` records the output hashes. `parity.json` and `default_differences.csv` separate same-capture agreement from historical agreement. `image_predictions.csv` contains the 7,182 score pairs in a completed local run.
- The verification run used about 32 GiB of run data before cleanup. Each new case requires at least 8 GiB free. `--host-mount` optionally checks an additional filesystem. Keep all shards through evaluation and verification. The sweep does not automatically delete its intermediates.

## Recalculate the summary

The public tables include [measured capacities](capacity.csv), [category metrics](metrics_by_category.csv), [ten-category means](macro_10.csv) and [paired differences](paired_delta_vs_default.csv). The last file uses each level minus the default in percentage points. Values are unrounded. Treat `selection_seed` as an integer or string when importing into spreadsheet software.

```bash
python -B release/tools/verify_beta_results.py docs/beta
python -B release/tools/verify_beta_results.py "$OUT" \
  --predictions "$OUT/image_predictions.csv"
```

The first command works offline from the four CSVs. The second additionally checks the fresh run's image IDs, support pairing and finite scores. Neither command needs the encoder. Recomputing metrics from pixel maps requires the private predictions and the original ground truth.

