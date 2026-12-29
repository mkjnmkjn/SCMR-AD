# Verification scope

## Full raw-data rerun

The full benchmark used version 0.2.0rc5. The raw-data commands ran from a fresh source archive. All reference CSVs, numerical inputs and executable Python statements remain unchanged in 0.2.0rc7. The current source includes additional verification tools.

| Experiment | Settings | Unique test images | Category metrics | Macro metrics |
|---|---|---:|---:|---:|
| MVTec 3D-AD | 10 categories × 3 shot sizes × 4 stages | 1,197 | 720 | 72 |
| Eyecandies | 10 categories × 3 shot sizes × 4 stages | 500 | 720 | 72 |
| MVTec 3D-AD sensitivity | 10 categories × 6 fractions | 1,197 | 360 | 36 |

The full runs used the same machine, locally installed CUDA stack, raw datasets and verified pretrained checkpoint. The sensitivity study reused the MVTec test identities. For each category it captured support and query features anew and shared that capture across fractions. Every unrounded metric matched the frozen reference. Re-evaluating the stored scores and maps against the original masks also reproduced the category values. The new scores and localization arrays agreed with the private historical records. See the [machine-readable coverage](RELEASE_STATUS.json) for counts.

A separate RC6 check covered bagel and ChocolateCookie at 1-shot, with 110 and 50 queries respectively. All 48 stage metrics matched. Both runs resumed successfully. Another 330 online calls matched the bagel reference. The full GPU results below are from RC5.

### Online measurements

The original Table 5 data contained 10,773 timings. The original rows reproduced all 15 displayed clock, throughput and memory values. We repeated the measurement twice, once using three complete passes per case (`paper`) and once using the original `online.py` per-image loop (`zip`). Each order produces 3,591 timed predictions per shot size. Both orders checked offline parity for every query. Wall-clock times can change with load, caching, hardware and run order.

| Source | Shot | Mean ms | P50 ms | P95 ms | FPS | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|
| Table 5 | 1 | 215.96 | 209.97 | 269.10 | 4.63 | 958.10 |
| Full passes | 1 | 214.87 | 207.02 | 278.34 | 4.65 | 955.01 |
| Per-image repeats | 1 | 212.68 | 206.98 | 274.59 | 4.70 | 955.01 |
| Table 5 | 2 | 234.36 | 216.95 | 320.39 | 4.27 | 958.10 |
| Full passes | 2 | 229.28 | 213.67 | 313.12 | 4.36 | 955.01 |
| Per-image repeats | 2 | 229.42 | 213.54 | 313.61 | 4.36 | 955.01 |
| Table 5 | 4 | 281.98 | 246.66 | 432.33 | 3.55 | 958.10 |
| Full passes | 4 | 277.12 | 235.48 | 427.95 | 3.61 | 955.01 |
| Per-image repeats | 4 | 277.39 | 237.25 | 428.48 | 3.61 | 955.01 |

The [unrounded summary](../reproduction/online_by_shot.csv) distinguishes the original measurements from the two new series. The [timing scope and stage breakdown](DETAILED_USAGE.md#online-timing) explain the observations. Use the [verification commands](../../verification/README.md) to repeat the measurements.

All completed cases passed a `--resume` run. The checks included the retained input bindings, hashes of predictions and feature bundles, and recovery of completed timing cases. The six-level run passed another restart after removal of its temporary capture and cache directories. Retain the paired feature bundles for validation and recovery.

## Earlier 0.2.0rc5 sensitivity and recovery test

A single RTX 4060 Ti processed all ten MVTec 3D-AD categories serially from the raw RGB/XYZ pairs. Each category used a fresh strict 1-shot capture, the first normal training example and four support views. Every original `run.py` case completed all four stages before the sensitivity branch scored its six memories. All 60 category–fraction cells passed. The 7,182 scores refer to 1,197 unique images repeated at six levels.

| Check | Observed outcome |
|---|---|
| Fresh capture | Ten captures and zero prior RGB feature cache hits |
| Memory identity | 0.10 matched F10 and 0.20 matched F20 elementwise and bytewise in all ten categories |
| Invariants | Constant final RGB row count, shared geometry and calibration, and identical query IDs and masks within each category |
| Zero replacement | All 1,197 images retained valid ring responses. Each level contained 89,569 ring query cells |
| Default, same capture | CIR and UMR scores, maps, IDs and masks matched the original entry point byte for byte |
| Default, archived CSVs | Maximum absolute difference was zero percentage points across all ten categories and the macro for each of the six CIR metrics |
| Recovery | A controlled stop after two saved predictions reused both and computed 58 more. A subsequent complete resume reused all 60 predictions and evaluations |
| Macro calculation | The independent verifier reproduced all 36 means in the recorded accumulation order and all 36 displayed percentages |

The alignment diagnostic flagged 32 query pairs with foreground IoU below 0.80 (24 carrot, four dowel and four rope). The support views had no warnings. Pairing uses the nonempty intersection of independently rasterized foreground masks. Every query was retained with the same mask at all six levels.

A separate accurate summation of the ten floating-point values can differ by up to 1.43 × 10⁻¹⁴ percentage points from ordered addition. All table comparisons use unrounded case values. The original manuscript reports the 1-shot foam I-AUROC as 92.2 in Table 1. The archived and reproduced value is 92.25000000000001, which Python formats directly as 92.3 at one decimal. The source table and the full-precision reference are preserved.

## Version and recovery

- The only Python change since RC6 is a comment header in the [Eyecandies adapter](../../release/src/scmr_ad_frontend/eyecandies/m3dm_geometry_v1.py). This changes the two source hashes in the [release record](RELEASE_STATUS.json). Use the original source and paths for `--resume`. Start a fresh output directory and a fresh batch ID when changing versions.
- The [pinned evaluator](../../release/src/scmr_ad/evaluation/_ads_au_pro.py), model checks and evaluation archive are unchanged. See [software notices](../../release/THIRD_PARTY_NOTICES.md).
- The [reference CSVs](../reproduction/) and [six-level results](../beta/) preserve the recorded precision. [Paper comparisons](../paper_results.md) identify the external reports.

## Local checks

Run these checks from the repository root. They use the local Python environment, synthetic inputs and packaged tables. They require no training or model inference.

```bash
sha256sum -c --quiet SHA256SUMS.txt
python -m pip check
python -B run.py --help
python -B prepare_dataset.py --help
python -B online.py --help
python -B run_beta.py --help
python -B release/tools/run_beta_sensitivity.py --help
python -B release/tools/verify_beta_results.py docs/beta
PYTHONPATH=release/src:release/tools python -B -m unittest discover -s release/tests -v
python -B release/tools/test_cfm99_unit.py
python -B -m unittest discover -s verification/tests -v
PYTHONPATH=release/src:release/tools python -B release/tools/test_eyecandies_metrics.py
PYTHONPATH=release/src:release/tools python -B release/tools/test_eyecandies_m3dm_adapter_v1.py
```

See [reproduction](DETAILED_USAGE.md) and [BBMA sensitivity](../beta/README.md) for the raw-data commands.
