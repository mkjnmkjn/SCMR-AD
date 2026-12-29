#!/usr/bin/env python3
"""Compare two already computed MVTec case outputs; no model or dataset access."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'release/src'))
from scmr_ad.core import MAP_KEYS, METHODS
from scmr_ad.prediction import load_predictions, validate_prediction, METHOD_NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-case',required=True,type=Path)
    p.add_argument('--candidate-case',required=True,type=Path)
    p.add_argument('--category',default='bagel')
    p.add_argument('--shot',default=1,type=int,choices=(1,2,4))
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    for c in (a.reference_case,a.candidate_case): validate_prediction(c,a.category,a.shot,42)
    x,xi,xs=load_predictions(a.reference_case,a.category,a.shot,42)
    y,yi,ys=load_predictions(a.candidate_case,a.category,a.shot,42)
    if set(xi)!=set(yi): raise RuntimeError('Different image inventory')
    lookup={uid:i for i,uid in enumerate(yi)}; idx=[lookup[uid] for uid in xi]
    rows=[]
    for key in sorted(set(x)-{'image_ids'}):
        v=x[key]; w=y[key][idx]
        if v.shape!=w.shape: raise RuntimeError('Shape mismatch '+key)
        rows.append({'array':key,'different_values':int(np.count_nonzero(v!=w)),
                     'max_abs_error':float(np.max(np.abs(v.astype(np.float64)-w.astype(np.float64)))),
                     'pass':bool(np.array_equal(v,w))})
    for k in METHODS:
        v=xs[k];w=ys[k][idx];err=float(np.max(np.abs(v-w)))
        rows.append({'score':METHOD_NAMES[k],'max_abs_error':err,'pass':bool(err<=1e-7)})
    ok=all(r['pass'] for r in rows)
    report={'status':'PASS' if ok else 'REJECTED_PARITY','category':a.category,'shot':a.shot,'seed':42,
            'images':len(xi),'reference':str(a.reference_case.resolve()),'candidate':str(a.candidate_case.resolve()),
            'model_loaded':False,'inference_executed':False,'rows':rows}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    return 0 if ok else 2
if __name__=='__main__': raise SystemExit(main())
