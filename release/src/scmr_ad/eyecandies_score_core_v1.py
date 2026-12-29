"""Eyecandies identity adapter for the frozen SCMR-AD feature-space scorer.

The predict_case body below is the verified release function with precisely one
change: CaseIdentity's dataset is eyecandies. Numerical functions, parameters,
calibration, budgets, storage dtypes and all four readouts remain the originals.
No monkeypatching, dynamic code execution, or edits to scmr_ad.core are used.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from pathlib import Path

from . import core as _frozen
from .core import (
    CaseIdentity, E0Predictor, E0_METHOD, F20, G20, CORE_METHOD,
    dilate_one, fixed_budget_banks, normalize, support_banks_input,
    score_g20_image, knn_distance, top_mean, calibrated, core_only_image_score,
    check, np, PROTOCOL, load_bundle, load_capture_paths,
)

FROZEN_CORE_SHA256 = "5d863651d046ff63f82da7e96087764e1ed9499f5eca8ff90128823000b26e4d"


def verify_frozen_math():
    """Require identical syntax and bindings, apart from one dataset literal."""
    original_path = Path(_frozen.__file__).resolve()
    original_sha = hashlib.sha256(original_path.read_bytes()).hexdigest()
    check(original_sha == FROZEN_CORE_SHA256,
          "Installed frozen scmr_ad/core.py differs from the reviewed release; keep existing results and inspect the source")
    expected = ast.parse(textwrap.dedent(inspect.getsource(_frozen.predict_case)))
    changed = 0
    for node in ast.walk(expected):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "CaseIdentity":
            check(len(node.args) == 5 and isinstance(node.args[0], ast.Constant)
                  and node.args[0].value == "mvtec3d", "Unexpected native CaseIdentity call")
            node.args[0].value = "eyecandies"
            changed += 1
    check(changed == 1, "Expected exactly one dataset identity adaptation")
    actual = ast.parse(textwrap.dedent(inspect.getsource(predict_case)))
    check(ast.dump(expected, include_attributes=False) == ast.dump(actual, include_attributes=False),
          "Eyecandies scorer has a numerical/control-flow change beyond dataset identity")
    names = (
        "CaseIdentity", "E0Predictor", "dilate_one", "fixed_budget_banks", "normalize",
        "support_banks_input", "score_g20_image", "knn_distance", "top_mean",
        "calibrated", "core_only_image_score", "check", "np", "load_bundle", "load_capture_paths",
    )
    for name in names:
        check(predict_case.__globals__[name] is _frozen.predict_case.__globals__[name],
              "Scoring function binding differs: " + name)
    for name in ("E0_METHOD", "F20", "G20", "CORE_METHOD", "PROTOCOL"):
        check(predict_case.__globals__[name] == _frozen.predict_case.__globals__[name],
              "Scoring constant differs: " + name)
    return {"status": "PASS_FROZEN_SCORING_MATH", "native_core_sha256": original_sha,
            "ast_identical_except_dataset": True, "changed_dataset_literals": changed,
            "numeric_bindings_identical": True, "dataset": "eyecandies"}


def predict_case(bundle_path, capture_path, category, shot, seed=42):
    check(shot in (1,2,4) and seed==42,'Only frozen First-K seed42 is enabled in Phase11A')
    b,ids,selected=load_bundle(bundle_path,category,shot)
    support,query=load_capture_paths(capture_path,category,ids,selected)
    masks=np.asarray(b['query_masks'],bool)
    identity=CaseIdentity('eyecandies',category,seed,shot,PROTOCOL)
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
