# Frozen DINOv2 backbone

Use DINOv2 ViT-B/14 from the official repository and its official pretrained checkpoint. The [recommended revision](https://github.com/facebookresearch/dinov2/tree/cd6f305e9289bcf9ea98b53feb54e650cd87516f) matches the four source digests recorded in the prior review. The full RC5 run verified all four files and the checkpoint in the local Hub cache. All 156 Python files matched the pin. Among the 201 tracked files, the only observed difference was `docs/README_CHANNEL_ADAPTIVE_DINO.md`. The file contents matched all 201 blobs at `cf3c71a7244d92c2c7da54f6efc89588daaf6f34`. This comparison establishes content agreement without identifying the checkout history. The isolated example runs used the complete recommended source tree and a local checkpoint with the required digest. Keep the hash checks enabled.

## New installation (Linux/WSL)

From the SCMR-AD repository root, choose a **new dedicated Hub directory** (do not overwrite an existing experimental cache). Install the compatible CUDA PyTorch stack first as described in the [README](../../README.md). The following commands require Git and curl.

```bash
HUB="${HUB:-$HOME/.cache/scmr-ad/dinov2-hub}"
REV=cd6f305e9289bcf9ea98b53feb54e650cd87516f
test ! -e "$HUB" && \
mkdir -p "$HUB/checkpoints" && \
git clone --no-checkout https://github.com/facebookresearch/dinov2.git \
  "$HUB/facebookresearch_dinov2_main" && \
git -C "$HUB/facebookresearch_dinov2_main" checkout --detach "$REV" && \
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o "$HUB/checkpoints/dinov2_vitb14_pretrain.pth"
```

Before running any model, verify the checkpoint and all four source digests. This invokes the existing hash validator without loading the checkpoint into PyTorch or executing inference.

```bash
PYTHONPATH=release/src python -B - "$HUB" <<'PYTHON'
from pathlib import Path
import sys
from scmr_ad.capture import _validate_hub
_validate_hub(Path(sys.argv[1]))
print("PASS_FROZEN_HUB_HASHES")
PYTHON
export SCMR_AD_HUB_DIR="$HUB"
```

`run.py` also accepts `--hub-dir "$HUB"`; use the same directory for `online.py`. If any check fails, stop and recover matching assets. Source and weights are not bundled. Only use trusted upstream assets matching the enforced hashes.

## Expected digests

| File | SHA-256 |
|---|---|
| `hubconf.py` | `e32569c4167116247796c0e58f470c826eca4e21e9fb90c569ce22a8845fc8fb` |
| `dinov2/models/vision_transformer.py` | `7799a260f2d7d0fe197331d08502fb8c542f9b7424723650f6a39b64fa2639ea` |
| `dinov2/hub/backbones.py` | `11c3b7e3da2a843ba5953191e8fc2027b37490313dfb315c0d4ad1a0ea31d27d` |
| `dinov2/hub/utils.py` | `c0533919016531b320bf9aef7cd7001249bc8ef8957cdb29246c15b67d5abdf8` |
| `checkpoints/dinov2_vitb14_pretrain.pth` | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` |

The [machine-readable pin](DINOV2_PIN.json) lists the source digests, checkpoint and revision information. The [verification record](VERIFICATION.md) describes the raw-data checks.
