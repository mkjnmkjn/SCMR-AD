# Paper comparison summaries

For each method the table gives mean I-AUROC / AUPRO@30% in percent. SCMR-AD is labeled Ours. TB denotes optimization of network parameters for the target task. TF denotes a frozen network on the target task. The [SCMR-AD CSVs](reproduction/) contain the underlying results. The other rows are values reported in [Cai et al., CMDS-AD v3, Tables 1 and 2](https://arxiv.org/pdf/2606.20300v3#page=11). The commands here reproduce the SCMR-AD rows only.

## MVTec 3D-AD

| Shot | Type | Method | Mean I-AUROC / AUPRO@30% |
|---:|---|---|---:|
| 1 | TB | M3DM | 73.9/90.2 |
| 1 | TB | CFM | 69.8/91.4 |
| 1 | TB | CMDS-AD | 79.6/94.2 |
| 1 | TF | PatchCore+FPFH | 59.9/88.3 |
| 1 | TF | CIF | 72.0/86.1 |
| 1 | TF | Ours | 82.6/94.8 |
| 2 | TB | M3DM | 76.5/90.6 |
| 2 | TB | CFM | 73.0/92.4 |
| 2 | TB | CMDS-AD | 83.0/94.8 |
| 2 | TF | PatchCore+FPFH | 61.4/88.6 |
| 2 | TF | CIF | 73.2/87.2 |
| 2 | TF | Ours | 85.7/95.2 |
| 4 | TB | M3DM | 79.3/92.4 |
| 4 | TB | CFM | 80.8/93.2 |
| 4 | TB | CMDS-AD | 87.1/95.8 |
| 4 | TF | PatchCore+FPFH | 64.3/90.4 |
| 4 | TF | CIF | 77.6/89.6 |
| 4 | TF | Ours | 90.2/96.2 |

## Eyecandies

| Shot | Type | Method | Mean I-AUROC / AUPRO@30% |
|---:|---|---|---:|
| 1 | TB | M3DM | 64.1/79.9 |
| 1 | TB | CFM | 63.2/77.5 |
| 1 | TB | CMDS-AD | 77.2/85.5 |
| 1 | TF | CIF | 69.5/69.2 |
| 1 | TF | Ours | 80.1/89.8 |
| 2 | TB | M3DM | 68.2/80.4 |
| 2 | TB | CFM | 70.1/81.7 |
| 2 | TB | CMDS-AD | 80.2/85.8 |
| 2 | TF | CIF | 73.6/71.3 |
| 2 | TF | Ours | 81.5/91.1 |
| 4 | TB | M3DM | 73.6/83.5 |
| 4 | TB | CFM | 74.6/83.1 |
| 4 | TB | CMDS-AD | 82.7/87.7 |
| 4 | TF | CIF | 75.1/75.6 |
| 4 | TF | Ours | 84.0/92.3 |

### Reading the CFM results

For MVTec 3D-AD, the source's [main Table 1](https://arxiv.org/pdf/2606.20300v3#page=11) and [appendix Table 11](https://arxiv.org/pdf/2606.20300v3#page=25) give different CFM AUPRO@30% means. The comparison above follows the main table throughout. The arithmetic check below uses the ten values as printed for each shot count. It cannot recover unrounded predictions.

| Shot | Main Table 1 | Average of displayed classes | Appendix Table 11 |
|---:|---:|---:|---:|
| 1 | 91.4 | 91.30 | 91.3 |
| 2 | 92.4 | 92.64 | 92.6 |
| 4 | 93.2 | 94.23 | 94.2 |

### Method references

- [Wang et al., M3DM, CVPR 2023](https://doi.org/10.1109/CVPR52729.2023.00776) · [Author manuscript](https://arxiv.org/abs/2303.00601)
- [Costanzino et al., CFM, CVPR 2024](https://doi.org/10.1109/CVPR52733.2024.01631) · [Author manuscript](https://arxiv.org/abs/2312.04521)
- [Lin et al., CIF, AAAI 2026](https://doi.org/10.1609/aaai.v40i9.37636)
- [Cai et al., CMDS-AD, ECCV 2026](https://doi.org/10.1007/978-3-032-37016-7_23) and the [v3 comparison tables](https://arxiv.org/abs/2606.20300v3)
- [Horwitz and Hoshen, Back to the Feature, CVPR Workshops 2023](https://doi.org/10.1109/CVPRW59228.2023.00298) for PatchCore+FPFH · [Author manuscript](https://arxiv.org/abs/2203.05550)

The source study describes First-K support. Its published comparisons do not establish identical preprocessing, software or hardware across all methods. Historical qualitative illustrations form a separate record and are omitted here.

See the [full-precision reference CSVs](reproduction/) and [verification record](release/VERIFICATION.md) for the measurement scope and the foam rounding case. The [BBMA table](beta/README.md) covers Table 3. The [reproduction guide](release/DETAILED_USAGE.md) reports the Table 4 ablation and the original Table 5 observations. Timing changes between runs.

### CFM software notice

The following [Article 4 notice](https://github.com/CVLAB-Unibo/crossmodal-feature-mapping/blob/63288af858baf773ae56971e6c917b6f62d4afcc/LICENSE.txt#L24-L26) applies to the CFM comparison software.

> Software developed by Alma Mater Studiorum - University of Bologna (Italy) and SACMI IMOLA S.C. (Italy). Alma Mater Studiorum - University of Bologna (Italy) and SACMI IMOLA S.C. (Italy), makes no warranties of any kind on the software and shall in no event be liable for damages of any kind in connection with the use and exploitation of the software.
