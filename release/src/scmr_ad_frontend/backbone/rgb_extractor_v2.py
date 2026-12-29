"""True no-SAM B4 upstream, without changing frozen G52.1 files.

The original G52 data bridge must compute base RGB/XYZ geometry before it
loads exact RGB. We capture that *geometry-only* foreground then invoke the
same RGB data loader and DINOv2-B encoder, but never construct SAM. Each
cache has an independent "true_no_sam" signature and case-local root.
"""
from __future__ import annotations
from .dinov2 import FrozenB4Extractor
from .config import MODEL, OFFSETS
from .rgb_cache import RGBEntryCache
from .rgb_dataset import MVTec3DRGBDataset
from .rgb_types import RGB_PROFILE_SPECS, ExactRGBEntries
from .feature_types import to_cpu_dino, zero_crop_meta, zero_clip_meta, compact_dino_entry

import gc
import hashlib
import json
import logging
import time
from typing import Mapping
import importlib.abc
import sys
from pathlib import Path

import numpy as np
import torch

LOG = logging.getLogger('G521-SAMFREE')


def _key(item):
    """Collision-safe RGB identity including train/test split and image path.

    MVTec 3D-AD legitimately reuses names such as good/018.png in train
    and test. Never key geometry masks by (defect_type, file_name) alone.
    """
    if not item.get('rgb_path'):
        raise RuntimeError('Missing rgb_path: cannot safely match RGB to XYZ ROI')
    p = Path(str(item['rgb_path'])).expanduser().resolve(strict=False)
    defect = str(item['defect_type'])
    name = str(item['file_name'])
    if p.name != name or p.parent.name != 'rgb' or p.parent.parent.name != defect:
        raise RuntimeError('Inconsistent RGB identity: '+str(p)+' / '+defect+' / '+name)
    if p.parent.parent.parent.name not in ('train', 'test'):
        raise RuntimeError('Missing train/test split in RGB path: '+str(p))
    return defect, name, str(p)


def _mask_hash(mask):
    m = np.ascontiguousarray(np.asarray(mask, bool))
    h = hashlib.sha256()
    h.update(json.dumps(list(m.shape)).encode('ascii'))
    h.update(np.packbits(m.reshape(-1)).tobytes())
    return h.hexdigest()


class Context:
    def __init__(self, offsets=OFFSETS):
        if tuple(offsets) != OFFSETS:
            raise RuntimeError('This protocol is exclusively DINOv2-B/14 B4')
        self.masks = {}
        self.calls = {'base_captures': 0, 'rgb_forwards': 0, 'sam_initializations': 0,
                      'rgb_preprocess_seconds': 0., 'rgb_forward_seconds': 0.,
                      'mask_build_seconds': 0., 'cache_hits': 0, 'cache_misses': 0}
        self.last_signature = None
        self.last_runtime = None
        self.sam_import_guard_active = False

    def capture_base(self, entries):
        """Only read geometry produced from raw XYZ, never anomaly labels or GT."""
        start = time.perf_counter()
        for b in entries:
            if not bool(b['depth_foreground_valid']):
                raise RuntimeError('Invalid geometry foreground: '+str(_key(b)))
            key = _key(b)
            mask = np.asarray(b['depth_global_mask'], bool)
            if mask.ndim != 2 or not mask.any() or mask.mean() >= 0.995:
                raise RuntimeError('Degenerate geometry ROI: '+str(key))
            parts = [np.asarray(x, bool) for x in b['depth_part_masks']]
            if key in self.masks:
                previous, previous_parts = self.masks[key]
                if (not np.array_equal(previous, mask) or
                    len(previous_parts) != len(parts) or
                    any(not np.array_equal(a, b) for a, b in zip(previous_parts, parts))):
                    raise RuntimeError('Conflicting geometry ROI for SAME RGB PATH '+str(key))
            else:
                self.masks[key] = (mask.copy(), [x.copy() for x in parts])
        self.calls['mask_build_seconds'] += time.perf_counter()-start
        self.calls['base_captures'] += len(entries)
        # One-way release; never retain the original RGB diagnostic tensor.
        for b in entries:
            b['rgb_dino'] = None

    def signature_payload(self, category, model, image_size, representation_seed):
        per_sample = [(list(k), _mask_hash(self.masks[k][0]),
                       [_mask_hash(p) for p in self.masks[k][1]])
                      for k in sorted(self.masks)]
        return {'study': 'G521_SAMFREE_B4_V1', 'source_identity_version': 'rgb_absolute_path_including_split_v2',
                'mode': 'no_sam_xyzforeground_dino_parts',
                'category': category, 'encoder': model, 'layer_offsets': [4],
                'image_size': image_size, 'representation_seed': representation_seed,
                'rgb_preprocess': 'v165r21_MVTec3DRGBDataset',
                'mask_sources_sha256': hashlib.sha256(
                    json.dumps(per_sample, sort_keys=True).encode('utf-8')).hexdigest()}

    def load(self, *, category, root_dir, official_univad_root, sam_ckpt_path,
             config_dir, cache_dir, cache_mode, k_shots, support_seed,
             representation_seed, device, dino_model='dinov2_vitb14',
             segmenter_device='cuda', sam_points_per_batch=64,
             staging_cache_dir=None, log_every=10, **other):
        from ..geometry.data_contracts import TimingBook
        if not self.sam_import_guard_active:
            raise RuntimeError("No-SAM import guard must be installed before RGB loading")
        if "v166g32lm.rgb_adapter" in sys.modules or "v166g32lm.segmenter" in sys.modules:
            raise RuntimeError("A legacy SAM-capable RGB module was imported before the no-SAM guard")
        if dino_model != 'dinov2_vitb14':
            raise RuntimeError('No-SAM B4 protocol requires dinov2_vitb14')
        spec = RGB_PROFILE_SPECS['f1_r6_fast_cached']
        if spec.requires_clip or spec.image_size != 448 or tuple(spec.layer_offsets) != OFFSETS:
            raise RuntimeError('Unexpected RGB frozen preprocessing profile')
        if cache_mode not in ('readonly','readwrite','refresh','off'):
            raise ValueError('Invalid cache mode')
        if len(self.masks) == 0:
            raise RuntimeError('Geometry ROI must be collected before RGB loader')
        signature = self.signature_payload(category,dino_model,spec.image_size,int(representation_seed))
        cache = RGBEntryCache(cache_dir, signature, mode=cache_mode)
        self.last_signature = str(cache.signature)
        train_data = MVTec3DRGBDataset(root_dir,category,'train',448,k_shots,int(support_seed))
        test_data = MVTec3DRGBDataset(root_dir,category,'test',448,None,int(representation_seed))
        datasets = [('train',train_data),('test',test_data)]
        ordered = {}; misses={}; hits={}
        for split, dataset in datasets:
            entries = [None]*len(dataset)
            missing=[]
            for i in range(len(dataset)):
                info=dataset.info(i)
                if _key(info) not in self.masks:
                    raise RuntimeError('No XYZ-derived geometry mask for '+str(_key(info)))
                item = cache.load(split,info,device=torch.device('cpu'))
                if item is None:
                    missing.append(i)
                else:
                    self._verify_entry(item, info)
                    entries[i] = compact_dino_entry(item)
            ordered[split]=entries
            misses[split]=missing
            hits[split]=len(dataset)-len(missing)
        missing_count=sum(len(x) for x in misses.values())
        if missing_count and cache_mode=='readonly':
            raise RuntimeError('No-SAM RGB cache misses in readonly mode')
        self.calls['cache_hits']+=sum(hits.values())
        self.calls['cache_misses']+=missing_count
        encoder=None
        try:
            if missing_count:
                devices=[torch.device(device).index or 0] if str(device).startswith('cuda') else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(int(representation_seed))
                    encoder=FrozenB4Extractor(role="rgb",model_type=dino_model,patch_size=14,
                                                    layer_offsets=OFFSETS).to(device).eval()
                for p in encoder.parameters():p.requires_grad_(False)
            for split,dataset in datasets:
                for position,i in enumerate(misses[split]):
                    info=dataset.info(i)
                    t0=time.perf_counter()
                    sample=dataset[i]
                    self.calls['rgb_preprocess_seconds']+=time.perf_counter()-t0
                    if str(device).startswith('cuda'):torch.cuda.synchronize(device)
                    t1=time.perf_counter()
                    with torch.inference_mode():
                        bundle=to_cpu_dino(encoder(sample['rgb']))
                    if str(device).startswith('cuda'):torch.cuda.synchronize(device)
                    self.calls['rgb_forward_seconds']+=time.perf_counter()-t1
                    self.calls['rgb_forwards']+=1
                    foreground,parts=self.masks[_key(info)]
                    use_parts=[np.asarray(p,bool).copy() for p in parts] or [foreground.copy()]
                    metadata={
                        'source':'xyz_geometry_no_sam',
                        'foreground_ratio':float(foreground.mean()),
                        'foreground_patch_count':int(np.count_nonzero(foreground)),
                        'preprocess_backend':'v16_5r1_pil_torchvision_exact_v1',
                        'entry_builder':'g521_samfree_b4_dino_only_v1',
                        'feature_batch_size':1,
                    }
                    entry={'dino':bundle,'clip':None,'global_mask':foreground.copy(),
                           'part_masks':use_parts,'coarse_masks':[],
                           'segmentation_metadata':metadata,'candidate_metadata':[],
                           'dino_crop_metadata':zero_crop_meta(),
                           'clip_crop_metadata':zero_clip_meta(),
                           'file_name':str(info['file_name']),
                           'defect_type':str(info['defect_type']),'label':int(info['label']),
                           'rgb_path':str(info['rgb_path']),'cache_hit':False}
                    self._verify_entry(entry,info)
                    cache.save(split,info,entry)
                    ordered[split][i]=compact_dino_entry(entry)
                    if position==0 or (position+1)%max(1,int(log_every))==0:
                        LOG.info('[TRUE-NO-SAM] %s %d/%d %s',split,position+1,
                                 len(misses[split]),info['file_name'])
                    del sample,bundle,entry
        finally:
            del encoder
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        for split,dataset in datasets:
            if any(e is None for e in ordered[split]) or len(ordered[split])!=len(dataset):
                raise RuntimeError('Incomplete No-SAM RGB features')
        result = ExactRGBEntries(
            train_entries=ordered['train'],test_entries=ordered['test'],
            timing=TimingBook().as_dict(),cache_signature=str(cache.signature),
            cache_signature_payload=dict(cache.signature_payload),
            train_cache_hits=hits['train'],train_cache_misses=len(misses['train']),
            test_cache_hits=hits['test'],test_cache_misses=len(misses['test']),
            support_seed=int(support_seed),representation_seed=int(representation_seed),
            sam_points_per_batch=0,staged_dino_hits=0,staged_dino_misses=0)
        self.last_runtime = {
            "dataset_class": "scmr_ad_frontend.backbone.rgb_dataset.MVTec3DRGBDataset",
            "cache_class": "scmr_ad_frontend.backbone.rgb_cache.RGBEntryCache",
            "entry_contract": "scmr_ad_frontend.backbone.rgb_types.ExactRGBEntries",
            "preprocess_contract": train_data.preprocess_contract,
            "cache_signature": str(cache.signature),
            "cache_signature_payload": dict(cache.signature_payload),
            "cache_stats": cache.stats.as_dict(),
            "profile": {
                "name": "f1_r6_fast_cached", "image_size": spec.image_size,
                "layer_offsets": list(spec.layer_offsets), "requires_clip": spec.requires_clip,
            },
            "legacy_rgb_dataset_used": False,
            "legacy_rgb_cache_used": False,
            "legacy_rgb_profile_table_used": False,
            "legacy_rgb_adapter_data_path_used": False,
        }
        return result

    def _verify_entry(self, entry,info):
        if _key(entry)!=_key(info) or int(entry['label'])!=int(info['label']):
            raise RuntimeError('RGB dataset identity mismatch')
        m=np.asarray(entry['global_mask'],bool)
        target=self.masks[_key(info)][0]
        if not np.array_equal(m,target):
            raise RuntimeError('No-SAM cache ROI differs from base XYZ ROI')
        if tuple(entry['dino'].grid_hw)!=(32,32) or entry['dino'].flat.shape[-1]!=768:
            raise RuntimeError('No-SAM RGB DINO shape mismatch')


class _NoSamImportBlocker(importlib.abc.MetaPathFinder):
    BLOCKED = {"v166g32lm.rgb_adapter", "v166g32lm.segmenter"}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.BLOCKED:
            raise ImportError("SCMR-AD no-SAM policy blocks legacy SAM-capable module: " + fullname)
        return None


def forbid_legacy_sam(context):
    """Block legacy SAM-capable RGB modules at the import boundary."""
    if any(name in sys.modules for name in _NoSamImportBlocker.BLOCKED):
        raise RuntimeError("Legacy SAM-capable modules were imported before the no-SAM guard")
    blocker = _NoSamImportBlocker()
    if not any(isinstance(x, _NoSamImportBlocker) for x in sys.meta_path):
        sys.meta_path.insert(0, blocker)
    context.sam_import_guard_active = True
    return {
        "sam_model_allowed": False,
        "sam_ckpt_required": False,
        "roi_source": "v166g1 XYZ global mask and DINO-clustered geometry parts",
        "actual_layer_offsets": [4],
        "cache_segregation": "no_sam_xyzforeground_dino_parts",
        "guard": "meta_path_import_block",
        "blocked_modules": sorted(_NoSamImportBlocker.BLOCKED),
    }
