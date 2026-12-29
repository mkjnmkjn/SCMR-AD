from scmr_ad_frontend.backbone.config import B4Config
from scmr_ad_frontend.backbone.config import (
    MODEL,
    OFFSETS,
    PATCH,
    RGB_SIZE,
    GEO_SIZE,
    WIDTH,
)

SEED = 42
RGB_VIEW = 4

SUPPORT_IDS = {
    1: ["000"],
    2: ["000", "001"],
    4: ["000", "001", "002", "003"],
}

QUERY_IDS = [f"{i:02d}" for i in range(50)]

ROT4_ANGLES = (0, 90, 180, 270)

RGB_IMAGE_SIZE = RGB_SIZE
GEOMETRY_IMAGE_SIZE = GEO_SIZE

RGB_GRID_SIZE = 32
GEOMETRY_GRID_SIZE = 40

FEATURE_DIM = WIDTH

def geometry_config():
    return B4Config(
        mode="s1_plane_dn40",
        dino_model=MODEL,
        dino_layer_offset=4,
        patch_size=PATCH,
        depth_normal_weight=0.5,
        normal_radius=2,
        q_low=2.0,
        q_high=98.0,
        max_values_per_image=50000,
    ).validate()


def expected_support(shot):
    if shot not in SUPPORT_IDS:
        raise ValueError(shot)
    return list(SUPPORT_IDS[shot])
