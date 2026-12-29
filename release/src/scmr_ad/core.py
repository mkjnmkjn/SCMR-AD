"""SCMR-AD feature-space inference. Frozen E0/BBMA/UMR/CIR math is imported verbatim.

The only inputs are strict-K features, normal support captures, and unlabeled query
captures. Historical scores, calibration receipts and GT are NOT inference inputs.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from mmvad.contracts import CaseIdentity
from mmvad.methods.e0.predictor import E0Predictor, E0_METHOD
from mmvad.methods.m2f.bank_builder import F20, dilate_one, fixed_budget_banks, normalize, support_banks_input
from mmvad.methods.m2g.unified_bank import G20, score_g20_image, knn_distance, top_mean, calibrated
from mmvad.methods.m2j.core_readout import CORE_METHOD, core_only_image_score
from .util import check

METHODS=(E0_METHOD,F20,G20,CORE_METHOD)
MAP_KEYS={E0_METHOD:'e0_pixel_maps',F20:'m2f20_pixel_maps',G20:'g20_pixel_maps',CORE_METHOD:'m2j_pixel_maps'}
PROTOCOL='G521_FEWSHOT_V2_CANONICAL_BLOCK_V2'
REQUIRED=('support_rgb','support_geo','support_group_id','support_view_id','support_angle','support_patch_id',
          'query_rgb','query_geo','query_image_id','query_patch_id','query_masks','query_image_manifest_json','metadata_json')

def load_bundle(path, category, shot):
    with np.load(path,allow_pickle=False) as z:
        check(set(REQUIRED)<=set(z.files),'Incomplete strict-K bundle')
        b={k:z[k] for k in REQUIRED}
    meta=json.loads(str(b.pop('metadata_json').item()))
    selected=[f'{i:03d}.png' for i in range(shot)]
    check(meta.get('version')=='G521_PAIRED_FEATURE_BUNDLE_V2','Feature schema mismatch')
    check(meta.get('sam_enabled') is False and meta.get('layer_offsets')==[4] and meta.get('one_based_block')==9 and meta.get('common_grid')==[32,32],'Backbone/grid/NoSAM mismatch')
    check(int(meta.get('k_shots',-1))==shot and meta.get('support_files')==selected,'Strict K metadata mismatch')
    s=meta.get('strict_k_protocol',{})
    check(s.get('query_features_rebuilt_under_k_specific_state') is True and s.get('test_gt_used_for_fit') is False,'Strict-K geometry state provenance missing')
    for key in ('depth_encoding_state_fit_input_files','scalar_depth_state_fit_input_files'):
        check(s.get(key)==selected,f'{key} mismatch')
    groups=np.asarray(b['support_group_id']).astype(str); angles=np.asarray(b['support_angle'])
    expected={f'{category}/train/good/{x}' for x in selected}
    check(set(groups)==expected,'Physical support identities mismatch')
    for g in expected:
        check(set(angles[groups==g].tolist())=={0,90,180,270},f'Incomplete ROT4: {g}')
    for split in ('support','query'):
        r,g=b[split+'_rgb'],b[split+'_geo']
        check(r.ndim==2 and g.ndim==2 and r.shape[1]==768 and g.shape[1]==1536 and len(r)==len(g)>0,f'{split} feature dimension mismatch')
        check(np.isfinite(r).all() and np.isfinite(g).all(),f'Nonfinite {split} features')
    # Parse only image IDs; do not pass label/GT fields to any algorithm.
    rows=json.loads(str(b.pop('query_image_manifest_json').item()))
    ids=[str(r['image_id']) for r in rows]
    check(len(ids)>0 and len(set(ids))==len(ids) and set(ids)==set(np.asarray(b['query_image_id']).astype(str)),'Query manifest identity mismatch')
    check(all(x.startswith(category+'/test/') for x in ids),'Query category/split mismatch')
    check(b['query_masks'].shape==(len(ids),32,32),'Query mask shape mismatch')
    return b,ids,selected

def load_capture_paths(manifest_path, category, ids, selected):
    path=Path(manifest_path).resolve(); raw=path.parent
    m=json.loads(path.read_text())
    check(m.get('category')==category,'Capture category mismatch')
    support={}; query={}
    for split, records, kind, result in [('train',m['support_records'],'support',support),('test',m['query_records'],'query',query)]:
        for r in records:
            if r.get('branch')!='rgb': continue
            check(r.get('split')==split,'Capture split mismatch')
            key=(str(r['source_id']),int(r['angle'])) if split=='train' else str(r['image_id'])
            p=(raw/kind/'rgb'/Path(r['path']).name).resolve()
            check(p.is_relative_to(raw) and p.is_file() and key not in result,f'Missing/duplicated RGB shard {key}: {p}')
            result[key]=p
    check(set(support)=={(f'{category}/train/good/{x}',a) for x in selected for a in (0,90,180,270)},'Capture support identity mismatch')
    check(set(query)==set(ids),'Capture query identity mismatch')
    return support,query

def predict_case(bundle_path, capture_path, category, shot, seed=42):
    check(shot in (1,2,4) and seed==42,'Only frozen First-K seed42 is enabled in Phase11A')
    b,ids,selected=load_bundle(bundle_path,category,shot)
    support,query=load_capture_paths(capture_path,category,ids,selected)
    masks=np.asarray(b['query_masks'],bool)
    identity=CaseIdentity('mvtec3d',category,seed,shot,PROTOCOL)
    # Refit calibration from support; no frozen calibrator or score is read.
    e0=E0Predictor(k=5,temperature=.05,chunk=32,n_folds=4,grid_size=32).fit_predict(b,case=identity,manifest=[{'image_id':x} for x in ids],masks=masks)
    ic=e0.readout_summary['image_calibrators']; pc=e0.readout_summary['pixel_calibrators']
    inputs=support_banks_input(b,selected,shot,support)
    banks,details=fixed_budget_banks(inputs['old_mem'],inputs['border_mem'],category=category,shot=shot,seed=seed,sample_seed=0)
    rb=banks[F20]; gb=normalize(b['support_geo'])
    check(len(rb)==inputs['old_rows'],'BBMA budget mismatch')
    qid=np.asarray(b['query_image_id']).astype(str); qp=np.asarray(b['query_patch_id'],np.int64)
    e0rows={r['image_id']:r for r in e0.image_rows}; rows=[]; gmaps=[]; fmaps=[]; valid=[]
    for i,uid in enumerate(ids):
        with np.load(query[uid],allow_pickle=False) as z:
            raw=np.asarray(z['features'],np.float32); rawmask=np.asarray(z['mask'],bool)
        common=masks[i]; check(raw.shape==(32,32,768),'RGB capture shape mismatch')
        ring=dilate_one(common)&~common&(np.linalg.norm(raw,axis=2)>1e-8)
        ix=np.flatnonzero(qid==uid); er=e0rows[uid]
        g=score_g20_image(common_rgb=b['query_rgb'][ix],common_geo=b['query_geo'][ix],common_patch_ids=qp[ix],common_mask=common,boundary_mask=ring,captured_rgb=raw,captured_rgb_mask=rawmask,rgb_bank=rb,geometry_bank=gb,image_calibrators=ic,pixel_calibrators=pc,historical_geometry_score=float(er['geometry_score']),historical_geometry_evidence=float(er['geometry_evidence']),chunk=48)
        cir=core_only_image_score(float(g['core_rgb_raw']),float(er['geometry_evidence']),ic['rgb'])
        check(cir==float(g['core_image_score']),'CIR score mismatch')
        # Phase10B standalone BBMA ablation: leave E0 common map unchanged;
        # only score the boundary with the F20 bank. Store float32 as Phase10B did.
        old_dist=knn_distance(b['query_rgb'][ix],inputs['old_mem'],chunk=48)
        check(abs(top_mean(old_dist)-float(er['rgb_score']))<=2e-4,'BBMA/E0 common RGB parity failed')
        ring_dist=g['ring_rgb_distances']
        f_raw=top_mean(np.concatenate((old_dist,ring_dist)))
        f_score=.5*(float(calibrated(f_raw,ic['rgb']))+float(calibrated(er['geometry_score'],ic['geometry'])))
        fm=np.asarray(e0.prediction.pixel_maps[i],np.float32).copy()
        fm[ring]=.5*calibrated(ring_dist,pc['rgb']); fmaps.append(fm)
        for method,score in [(E0_METHOD,er['final_score']),(F20,f_score),(G20,g['final_score']),(CORE_METHOD,cir)]:
            rows.append({'category':category,'shot':shot,'seed':seed,'method':method,'image_id':uid,'image_score':float(score)})
        gmaps.append(np.asarray(g['pixel_map'],np.float16)); valid.append(common|ring)
    gm=np.stack(gmaps)
    maps={'image_ids':np.asarray(ids,dtype='U'),'e0_pixel_maps':np.asarray(e0.prediction.pixel_maps,np.float32),'m2f20_pixel_maps':np.stack(fmaps),'g20_pixel_maps':gm,'m2j_pixel_maps':gm.copy(),'common_masks':masks,'valid_masks':np.stack(valid)}
    info={'identity':{'category':category,'shot':shot,'seed':seed,'support_files':selected},'readout_summary':e0.readout_summary,'calibration_audit':list(e0.calibration_audit),'bank_details':details[F20],'bank_rows':len(rb),'geometry_rows':len(gb),'test_labels_used_in_inference':False,'test_gt_used_in_inference':False,'historical_scores_or_maps_used_in_inference':False}
    return maps,rows,info
