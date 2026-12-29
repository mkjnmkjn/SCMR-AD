"""Exact online alignment: keep RGB tokens on GPU and return CPU KNN inputs."""
import numpy as np

def req(ok, message):
    if not ok:
        raise RuntimeError(message)

def make_masks(cv2, depth_mask):
    m=depth_mask.astype(np.uint8)
    return (cv2.resize(m,(32,32),interpolation=cv2.INTER_NEAREST).astype(bool),
            cv2.resize(m,(40,40),interpolation=cv2.INTER_NEAREST).astype(bool))

def alignment_torch(p,rgb_flat,depth_flat,normal_flat,depth_mask,return_debug,resizer):
    """Keep RGB tokens on GPU, preserve original CPU Geometry normalization.
    Only required scoring inputs return to host, with optional full grid for parity.
    """
    t=resizer.torch; device=resizer.device
    # Keeping NumPy normalization/weighting exact is deliberate, not a fallback.
    fused=p._combine_depth_normal_flats(depth_flat,normal_flat,p.depth_normal_weight)
    rm,gm=make_masks(p._cv2,depth_mask)
    with t.inference_mode():
        rgb_t=rgb_flat if t.is_tensor(rgb_flat) else t.from_numpy(np.ascontiguousarray(rgb_flat)).to(device)
        rgb_t=rgb_t.to(device=device).reshape(32,32,768).to(t.float16).to(t.float32)
        geo_t=t.from_numpy(np.ascontiguousarray(fused,np.float32)).to(device).reshape(40,40,1536).to(t.float16).to(t.float32)
        gm_t=t.from_numpy(np.ascontiguousarray(gm)).to(device)
        g32_t,gm32_t=resizer.resize(geo_t,gm_t)
        rm_t=t.from_numpy(np.ascontiguousarray(rm)).to(device)
        common_t=rm_t&gm32_t
        ids_t=t.nonzero(common_t.reshape(-1),as_tuple=False).reshape(-1)
        req(ids_t.numel()>0,'Empty common foreground')
        qg_t=g32_t.reshape(-1,1536).index_select(0,ids_t).to(t.float16).to(t.float32)
        rgb=rgb_t.cpu().numpy(); gm32=gm32_t.cpu().numpy();common=common_t.cpu().numpy()
        ids=ids_t.to(t.int16).cpu().numpy(); qg=qg_t.cpu().numpy()
        qr=rgb.reshape(-1,768)[ids]
        # Full aligned geometry grid is debug-only; CPU KNN needs just query_geo.
        g32=g32_t.cpu().numpy() if return_debug else None
        return rgb,g32,rm,gm32,common,ids,qr,qg
