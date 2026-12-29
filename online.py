#!/usr/bin/env python3
"""Run the final MVTec 3D-AD online predictor; no test-feature cache."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'release/src'))
for key, value in [('OMP_NUM_THREADS','4'),('MKL_NUM_THREADS','4'),('OPENBLAS_NUM_THREADS','1')]:
    os.environ.setdefault(key, value)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state-dir', required=True, type=Path)
    p.add_argument('--dataset-root', required=True, type=Path)
    p.add_argument('--hub-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--torch-threads', type=int, default=4)
    p.add_argument('--reference-case', type=Path, default=None,
                   help='Optional read-only comparison with already computed paper predictions')
    a=p.parse_args(argv)
    if a.repeats < 1 or a.warmup < 0 or a.torch_threads < 1:
        p.error('Invalid repeats, warmup or thread count')
    import numpy as np
    import torch
    from scmr_ad.deployment.predictor import SCMRADPredictor
    from scmr_ad.deployment.provenance import sha256
    from scmr_ad.core import METHODS, MAP_KEYS
    from scmr_ad.prediction import load_predictions, validate_prediction
    torch.set_num_threads(a.torch_threads)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    state=a.state_dir.resolve(strict=True); dataset=a.dataset_root.resolve(strict=True)
    out=a.output.resolve()
    for protected in (state, dataset, ROOT/'release/src', Path(a.hub_dir or torch.hub.get_dir()).resolve()):
        if out.is_relative_to(protected) or protected.is_relative_to(out):
            raise RuntimeError('Choose a separate output directory: '+str(out))
    out.mkdir(parents=True, exist_ok=False)
    before={p.name:sha256(p) for p in state.iterdir() if p.is_file()}
    if a.hub_dir is not None:
        hub=a.hub_dir
    else:
        hub=Path(os.environ.get('SCMR_AD_HUB_DIR') or torch.hub.get_dir())
    model=SCMRADPredictor.load(state_dir=state,hub_dir=hub,rgb_root=dataset,xyz_root=dataset,device=a.device)
    pairs=model.list_test_samples()
    if not pairs: raise RuntimeError('No query pairs')
    reference=None
    if a.reference_case:
        validate_prediction(a.reference_case, model.category, model.shot, model.seed)
        maps,ids,scores=load_predictions(a.reference_case,model.category,model.shot,model.seed)
        reference={uid:(float(scores[METHODS[3]][i]),float(scores[METHODS[2]][i]),maps[MAP_KEYS[METHODS[3]]][i]) for i,uid in enumerate(ids)}
        if len(reference)!=len(pairs): raise RuntimeError('Reference query count mismatch')
    for i in range(a.warmup):
        model.predict_one(*pairs[i%len(pairs)])
    rows=[]; ids=[]; image_scores=[]; g20_scores=[]; pixel_maps=[]
    max_cir=max_g20=0.; different_pixels=0
    seen=set()
    for i,pair in enumerate(pairs,1):
        first=None
        for rep in range(a.repeats):
            torch.cuda.synchronize(model.device)
            torch.cuda.reset_peak_memory_stats(model.device)
            t=time.perf_counter()
            result=model.predict_one(*pair)
            torch.cuda.synchronize(model.device)
            wall=(time.perf_counter()-t)*1000
            uid=result['image_id']; score=result['image_score']; g20=result['g20_image_score_audit_only']; pixel=result['pixel_map']
            if not np.isfinite(score) or not np.isfinite(g20) or pixel.shape!=(32,32) or not np.isfinite(pixel).all():
                raise RuntimeError('Invalid prediction '+uid)
            if result['feature_cache_used'] or result['dino_forwards']!=3 or result['query_retrieval_passes']!=4:
                raise RuntimeError('Unexpected online computation contract')
            if first is None:
                first=(uid,score,g20,pixel.copy())
            else:
                if first[:3]!=(uid,score,g20) or not np.array_equal(first[3],pixel):
                    raise RuntimeError('Repeated prediction differs: '+uid)
            if reference is not None:
                ref=reference[uid]
                max_cir=max(max_cir,abs(score-ref[0])); max_g20=max(max_g20,abs(g20-ref[1]))
                different_pixels+=int(np.count_nonzero(pixel!=ref[2]))
            row={'category':model.category,'shot':model.shot,'seed':model.seed,'image_id':uid,'repeat':rep+1,
                 'image_score':score,'g20_score':g20,'wall_ms':wall,'dino_forwards':3,'query_retrieval_passes':4,
                 'feature_cache_used':False,'peak_gpu_allocated_bytes':int(torch.cuda.max_memory_allocated(model.device)),
                 'peak_gpu_reserved_bytes':int(torch.cuda.max_memory_reserved(model.device))}
            for key,value in result['timing'].items(): row[key.removesuffix('_seconds')+'_ms']=float(value)*1000
            rows.append(row)
        uid,score,g20,pixel=first
        if uid in seen: raise RuntimeError('Duplicate query '+uid)
        seen.add(uid);ids.append(uid);image_scores.append(score);g20_scores.append(g20);pixel_maps.append(pixel)
        if i%25==0 or i==len(pairs): print(f'[ONLINE] {model.category} K{model.shot} {i}/{len(pairs)}',flush=True)
    if reference is not None and seen!=set(reference): raise RuntimeError('Reference query identities differ')
    after={p.name:sha256(p) for p in state.iterdir() if p.is_file()}
    parity=reference is None or (max_cir<=1e-7 and max_g20<=1e-7 and different_pixels==0)
    ok=before==after and parity
    def stats(col):
        x=np.asarray([r[col] for r in rows],np.float64)
        if not np.isfinite(x).all() or np.any(x<0): raise RuntimeError('Invalid timing: '+col)
        return {'mean_ms':float(x.mean()),'p50_ms':float(np.median(x)),'p95_ms':float(np.percentile(x,95))}
    stage_keys=[key for key in rows[0] if key.endswith('_ms')]
    summary={'status':'PASS' if ok else 'FAILED_PARITY_OR_STATE_MUTATION','dataset':'mvtec3d','category':model.category,
             'shot':model.shot,'seed':model.seed,'images':len(ids),'timed_predictions':len(rows),'warmup_predictions':a.warmup,
             'repeats':a.repeats,'device':str(torch.cuda.get_device_name(model.device)),'backend':'CUDA_FP64_NORMAL_ALIGN_BLOCK9',
             'state_unchanged':before==after,'test_feature_cache_used':False,'reference_compared':reference is not None,
             'max_cir_error':max_cir if reference is not None else None,'max_umr_score_error':max_g20 if reference is not None else None,
             'different_umr_pixels':different_pixels if reference is not None else None,
             'peak_gpu_allocated_mib':max(r['peak_gpu_allocated_bytes'] for r in rows)/1048576,
             'peak_gpu_reserved_mib':max(r['peak_gpu_reserved_bytes'] for r in rows)/1048576,
             'timing':{col:stats(col) for col in stage_keys}}
    mean=summary['timing']['raw_to_prediction_ms']['mean_ms'];summary['equivalent_sequential_fps']=1000/mean
    np.savez_compressed(out/'online_predictions.npz',image_ids=np.asarray(ids),image_scores=np.asarray(image_scores,np.float64),g20_scores=np.asarray(g20_scores,np.float64),pixel_maps=np.asarray(pixel_maps,np.float16))
    with (out/'timing.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2,allow_nan=False))
    return 0 if ok else 2

if __name__=='__main__': raise SystemExit(main())
