# Third-party notices

## M3DM

The [Eyecandies adapter](src/scmr_ad_frontend/eyecandies/m3dm_geometry_v1.py) adapts [M3DM preprocessing](https://github.com/TencentYoutuResearch/AnomalyDetection-M3DM/blob/bd8151a4563ee7445bdc32d01b2a3b384e4d54f5/utils/preprocess_eyecandies.py). Copyright (C) 2023 THL A29 Limited, a Tencent company. All rights reserved. The 2026-11-29 adaptation vectorizes depth projection and background removal. The notice added on 2026-12-29 leaves execution unchanged. The [Academic Public License](../LICENSE) covers the combined source distribution. The complete [upstream terms and warranty disclaimer](LICENSES/M3DM-UPSTREAM-LICENSE.txt) include the original appendix.

## Evaluation

- [3D-ADS](https://github.com/eliahuhorwitz/3D-ADS/blob/612eb7b3ef873212461a836861c480eece7fd6e3/utils/au_pro_util.py) supplies the unchanged [PRO utility](src/scmr_ad/evaluation/_ads_au_pro.py). Copyright 2022 Eliahu Horwitz and Yedid Hoshen. [MIT license](LICENSES/3D-ADS-MIT.txt). Its MVTec attribution is preserved.
- MVTec Software GmbH supplies the unmodified [evaluation package](src/scmr_ad/resources/evaluation_code.tar.xz). Copyright 2021 MVTec Software GmbH. [BSD 3-Clause license](LICENSES/MVTec-EVALUATION-BSD-3-CLAUSE.txt).
- [CFM](https://github.com/CVLAB-Unibo/crossmodal-feature-mapping/tree/63288af858baf773ae56971e6c917b6f62d4afcc) is a comparison method and a reference for the 99-threshold protocol. The evaluator uses the 3D-ADS utility. The CFM model, training code and baseline images are excluded.

### CFM software notice

The following [Article 4 notice](https://github.com/CVLAB-Unibo/crossmodal-feature-mapping/blob/63288af858baf773ae56971e6c917b6f62d4afcc/LICENSE.txt#L24-L26) applies to the CFM comparison software.

> Software developed by Alma Mater Studiorum - University of Bologna (Italy) and SACMI IMOLA S.C. (Italy). Alma Mater Studiorum - University of Bologna (Italy) and SACMI IMOLA S.C. (Italy), makes no warranties of any kind on the software and shall in no event be liable for damages of any kind in connection with the use and exploitation of the software.

## External inputs

[DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2/tree/cd6f305e9289bcf9ea98b53feb54e650cd87516f) is obtained separately under [Apache 2.0](LICENSES/DINOv2-LICENSE.txt). The datasets, model weights and raw predictions are external. See [data sources and terms](../docs/release/PROVENANCE.md) and the [backbone setup](../docs/release/BACKBONE.md).
