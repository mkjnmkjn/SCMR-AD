# Reproducing and checking SCMR-AD

Run these commands from the extracted SCMR-AD root on Linux or WSL. Use the [setup instructions](../README.md#setup) and the [frozen DINOv2 source and checkpoint](../docs/release/BACKBONE.md). The examples use a single NVIDIA GPU. Keep the complete source directory writable. Put the external output directory, datasets and Hub outside the repository. Eyecandies also creates local working files as described below.

## Inputs

```bash
export DATA="$HOME/data/mvtec_3d"
export EYE="$HOME/data/eyecandies"
export HUB="$HOME/.cache/scmr-ad/dinov2-hub"
export RESULTS="$HOME/scmr-ad-results"
mkdir -p "$RESULTS"
sha256sum -c --quiet SHA256SUMS.txt
python -m pip check
```

Choose a new results directory for each experiment. The ten MVTec 3D-AD categories require the original paired RGB and XYZ files and the native ground-truth masks. Eyecandies uses the public test split, view 4, the depth inputs with their metadata, and the original masks. See the [input layouts](../docs/release/DETAILED_USAGE.md#input-layouts).

## Three commands for the SCMR-AD accuracy tables

Run the commands in sequence. Each of the first two runs covers 10 categories and three support sizes. Each support size uses the first K normal samples and seed 42. A single run already reports all four cumulative stages. The Eyecandies files use IDR as the name for E0. The final stage is CIR.

```bash
python -B run.py --dataset mvtec3d --dataset-root "$DATA" --hub-dir "$HUB" \
  --categories all --shots 1 2 4 --seed 42 --device cuda:0 \
  --export-online-state --output "$RESULTS/mvtec"

python -B run.py --dataset eyecandies --dataset-root "$EYE" --hub-dir "$HUB" \
  --categories all --shots 1 2 4 --seed 42 --device cuda:0 \
  --batch-id eye_full --output "$RESULTS/eye"

python -B run_beta.py --dataset-root "$DATA" --hub-dir "$HUB" \
  --output "$RESULTS/beta6" --device cuda:0 \
  --betas 0.00 0.05 0.10 0.15 0.20 0.24
```

The main benchmark uses β = 0.20. The sensitivity command starts a fresh MVTec 3D-AD 1-shot capture for each category. It runs the default method, then reuses that capture across the six memory fractions. All six fractions retain the ring queries, UMR and CIR. The two routes to 0.20 allow a separate prediction check.

Keep `--export-online-state` on the MVTec command if online timing will be measured. Support export must take place before cleanup. It does not change the scoring protocol.

## Compare the outputs

```bash
python -B verification/compare_results.py --repo . --out "$RESULTS/checks" \
  --mvtec3d "$RESULTS/mvtec" --eyecandies "$RESULTS/eye" --beta6 "$RESULTS/beta6"

python -B release/tools/verify_beta_results.py "$RESULTS/beta6" \
  --predictions "$RESULTS/beta6/image_predictions.csv"
```

The first check uses only the Python standard library. It accepts one or more of the three result directories. It joins by category, support size, stage and fraction, rejects duplicates and incomplete or nonfinite results, and checks the equal-category means by independent summation. It compares six unrounded metrics on each row and records both the raw differences in percentage points and agreement at two decimals. Review the files ending in `_deltas.csv` and `_compare.json`.

| Run | Category rows | Mean rows | Category metrics | Mean metrics |
|---|---:|---:|---:|---:|
| MVTec 3D-AD | 120 | 12 | 720 | 72 |
| Eyecandies | 120 | 12 | 720 | 72 |
| MVTec 3D-AD β | 60 | 6 | 360 | 36 |

A zero difference describes this comparison only. Floating-point behavior can vary across hardware and dependency versions. If the checker exits with a difference, retain the new measurements and inspect the affected rows, model files, support images, evaluation protocol and software versions. Keep the original reference CSVs unchanged.

For a stronger check, re-evaluate the saved predictions against their raw ground truth. This requires the original output paths and the same executable sources. These checks run the released metric implementations in a separate process, without extracting new features. The independent pairwise image AUROC check gives half credit for ties.

```bash
python -B verification/audit_mvtec.py --dataset-root "$DATA" \
  --mvtec "$RESULTS/mvtec" --out "$RESULTS/checks"
python -B verification/audit_eyecandies.py --dataset-root "$EYE" \
  --eye "$RESULTS/eye" --out "$RESULTS/checks"
python -B verification/audit_mvtec.py --dataset-root "$DATA" \
  --mvtec "$RESULTS/mvtec" --beta6 "$RESULTS/beta6" --out "$RESULTS/checks"
```

The first check assumes the MVTec command above with default cleanup and exported online state. The second verifies the original 512 × 512 public masks, pairing, view 4 and the Eyecandies evaluation records. The third also compares results from the two separate MVTec 1-shot captures, checks the six fractions against the same image identities and masks, and checks scores and maps at 0.20. Use the same source path that recorded the original run. A copy of the CSVs is enough for the numerical table check. Re-auditing captures needs the original receipts, input files, case folders, feature bundles and state. A detached source copy will fail the module-origin checks on another checkout's captures.

## Online timing for all 30 cases

To reproduce the sample order of the original efficiency study, run the following after the MVTec command. The wrapper uses the released predictor and traverses the full test split three times for each category and support size. Each case first makes two unmeasured predictions on its first test image.

```bash
python -B verification/run_online_matrix.py --order paper \
  --dataset-root "$DATA" --hub-dir "$HUB" --mvtec "$RESULTS/mvtec" \
  --output "$RESULTS/online_paper" --device cuda:0
```

To check the shipped `online.py` interface on all 30 cases, run the next command separately. It calls that entry point directly. The default interface repeats each sample three times before moving to the next sample and warms up on two successive images.

```bash
python -B verification/run_online_matrix.py --order zip \
  --dataset-root "$DATA" --hub-dir "$HUB" --mvtec "$RESULTS/mvtec" \
  --output "$RESULTS/online_zip" --device cuda:0
```

Each order gives 1,197 images × 3 repeats for every shot setting, totaling 10,773 timed predictions. Keep the two orders separate. Close other GPU-intensive programs before measuring. The predictor takes raw RGB and XYZ files for each query. It checks CIR and UMR image scores against the exported case with a maximum absolute tolerance of 1e-7 and checks all UMR/CIR pixel values for exact equality. The reference is used for verification only. The ZIP entry point loads it before timing. The full-pass wrapper reads it after all timed predictions.

Report `by_shot.csv`. It pools the per-image `raw_to_prediction_ms` observations within each shot size before computing the mean, P50 and P95. Serial FPS equals 1,000 divided by the mean in milliseconds. Peak allocated GPU memory is the maximum PyTorch allocation across all timed calls. The process also writes `by_case.csv`, `by_repeat.csv` and `timing_all.csv`. Timing excludes initialization, support preparation, calibration, warm-up, metric evaluation and file writing. Hardware, CPU load, disk cache and execution order can affect the measured latency.

## Offline tests

The following tests use synthetic timing records, small synthetic maps and the packaged reference tables. They do not load the model or read benchmark data.

```bash
python -B -m unittest discover -s verification/tests -v
```

## Recovery and storage

- Add `--resume` to the interrupted command, preserving its paths, device, options and batch ID. A completed timing case is checked before reuse. A partially timed case starts again from its first timed image.
- The MVTec benchmark removes the raw capture and caches for each validated category and shot size. Eyecandies removes regenerable geometry payloads, raw feature shards and caches. Both keep the paired feature bundles needed for validation.
- Eyecandies also writes working views and per-case folders under `release/experiments/eyecandies_main/`. Keep them for recovery. Run a separate fresh experiment from a new writable source copy if materialized views already belong to another dataset. An incomplete capture without a valid receipt can require a new run.
- The β study retains the intermediate features for its checks. Allow about 45 GiB for that command on both the execution volume and the underlying host volume. On WSL, `--host-mount /mnt/d` can be added to the MVTec and β commands if D is the actual host drive.
