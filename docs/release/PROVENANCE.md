# Data and code sources

## Datasets

| Dataset | Scientific reference | Inputs for this benchmark | Terms |
|---|---|---|---|
| [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) | [Bergmann, Jin, Sattlegger and Steger, VISAPP 2022](https://doi.org/10.5220/0010865000003124) | Original RGB, organized XYZ and test masks. Ten categories, 1,197 queries. | © 2021 MVTec Software GmbH. [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The evaluation code has separate terms. |
| [Eyecandies](https://eyecan-ai.github.io/eyecandies/) | [Bonfiglioli et al., ACCV 2022](https://doi.org/10.1007/978-3-031-26348-4_27) · [Author manuscript](https://arxiv.org/abs/2210.04570) | [Manual download](https://eyecan-ai.github.io/eyecandies/download). Ten categories, 500 public test queries, RGB view 4. | Obtain the data from the provider. Check the provider's terms before sharing any examples. The sample-code repository has its own license. |

Keep all raw files outside this source tree. The package contains numerical summaries, with no dataset images, masks, point clouds, sample collages or prediction arrays. The [input guide](DETAILED_USAGE.md#input-layouts) shows the expected folder structure.

## Frozen model and evaluation

- [DINOv2](https://github.com/facebookresearch/dinov2/blob/cd6f305e9289bcf9ea98b53feb54e650cd87516f/README.md#license) supplies the standard ViT-B/14 backbone. Follow the [pinned setup](BACKBONE.md) and check the four source files and checkpoint. The pretrained checkpoint and its source are external.

- The bundled [MVTec evaluation archive](https://mvtec-datasets.com/datasets/mvtec_3d_anomaly_detection/evaluation_code.tar.xz) is unchanged. SHA-256 `e954d5c46cbee537d0704b67a3efc301d3931238483597dbb328b238e967a990`. Its BSD 3-Clause license is present both in the archive and [separately](../../release/LICENSES/MVTec-EVALUATION-BSD-3-CLAUSE.txt).
- The 99-threshold evaluator calls [the original 3D-ADS utility](../../release/src/scmr_ad/evaluation/_ads_au_pro.py). See the [software notices](../../release/THIRD_PARTY_NOTICES.md) for the license texts.
- The MVTec paper protocol evaluates maps at 224 × 224. Eyecandies evaluates against the native 512 × 512 masks. I-AUROC uses the method's image score. The map-maximum diagnostic in the MVTec CSV is separate.

## Eyecandies geometry

The [geometry adapter](../../release/src/scmr_ad_frontend/eyecandies/m3dm_geometry_v1.py) uses the [Tencent M3DM implementation](https://github.com/TencentYoutuResearch/AnomalyDetection-M3DM/blob/bd8151a4563ee7445bdc32d01b2a3b384e4d54f5/utils/preprocess_eyecandies.py) for depth projection and background removal. See [provenance](M3DM_UPSTREAM_PROVENANCE.json) and the [license](../../LICENSE).

## Reproduction boundaries

The commands reproduce SCMR-AD. The [comparison tables](../paper_results.md) identify the literature sources of other methods. The [verification guide](../../verification/README.md) covers saved outputs and the [verification record](VERIFICATION.md) distinguishes the benchmark from later checks.
