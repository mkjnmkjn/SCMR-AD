"""B4 configuration: no legacy default override or layer hook."""
from dataclasses import asdict, dataclass
MODEL = "dinov2_vitb14"
OFFSETS = (4,)
PATCH = 14
RGB_SIZE = 448
GEO_SIZE = 560
WIDTH = 768
MODES = {"s1_plane_dn40": {"family": "spatial", "depth_variant": "plane_black", "grid_size": 40}}

@dataclass(frozen=True)
class B4Config:
    mode: str = "s1_plane_dn40"
    top_ratio: float = 0.02
    cap_per_angle: int = 12000
    pixel_samples_per_group: int = 512
    nn_chunk: int = 4096
    normal_radius: int = 2
    normal_rotation: str = "image_xy"
    depth_normal_weight: float = 0.5
    dino_model: str = "dinov2_vitb14"
    dino_layer_offset: int = 4
    patch_size: int = 14
    q_low: float = 2.0
    q_high: float = 98.0
    max_values_per_image: int = 50000
    atol: float = 1e-6

    def validate(self):
        if self.mode != "s1_plane_dn40":
            raise ValueError(f"Unknown G44-front mode: {self.mode}")
        if self.top_ratio != 0.02 or self.cap_per_angle != 12000 or self.atol != 1e-6:
            raise ValueError("G44-front freezes Top-2%, 12000 tokens/angle, atol=1e-6")
        if self.normal_radius != 2:
            raise ValueError("G44-front freezes normal_radius=2 from G44-0 plateau audit")
        if self.depth_normal_weight != 0.5:
            raise ValueError("G44-front freezes Depth/Normal weight=0.5; fixed-weight search is closed")
        if self.normal_rotation not in ("image_xy", "fixed_xyz"):
            raise ValueError("Invalid normal rotation policy")
        if not 0.0 <= self.q_low < self.q_high <= 100.0:
            raise ValueError("Invalid quantiles")
        if self.patch_size != 14:
            raise ValueError("This candidate assumes DINOv2 ViT-B/14 patch size 14")
        if self.dino_layer_offset != 4 or self.dino_model != "dinov2_vitb14":
            raise ValueError("This candidate freezes DINOv2-B/14 offset=4")
        return self

    @property
    def spec(self):
        return MODES[self.mode]

    @property
    def grid_size(self) -> int:
        return int(self.spec["grid_size"])

    @property
    def input_size(self) -> int:
        return self.grid_size * self.patch_size

    @property
    def depth_variant(self) -> str:
        return str(self.spec["depth_variant"])

    @property
    def family(self) -> str:
        return str(self.spec["family"])

    def as_dict(self):
        out = asdict(self)
        out.update({
            "family": self.family,
            "depth_variant": self.depth_variant,
            "grid_size": self.grid_size,
            "input_size": self.input_size,
        })
        return out
