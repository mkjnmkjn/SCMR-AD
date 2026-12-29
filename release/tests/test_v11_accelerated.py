"""Numerical tests of the release's direct acceleration kernels and evaluator.
CPU is used by default. Run this file with --cuda for a real CUDA kernel test.
No real dataset, DINO weights, or previous experiments are required.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from scmr_ad_frontend.accelerated import normal_image_fp64, stored_grid_resizer, block9_patch_tokens
from scmr_ad_frontend.geometry.normals import normal_image
from scmr_ad_frontend.alignment import resize_masked_features
from scmr_ad_frontend.eyecandies.m3dm_geometry_v1 import m3dm_normal_image
from scmr_ad_frontend.capture_b4 import configured_hub_dir, checkpoint_candidate
from scmr_ad.evaluation import paper224
from test_evaluation import EvaluationBoundaryTests as Fixture

DEVICE = 'cpu'

class V11Numerics(unittest.TestCase):
    def test_hub_directory_exact(self):
        previous = torch.hub.get_dir()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                hub = Path(tmp) / 'custom_cache' / 'hub'
                path = hub / 'checkpoints' / 'dinov2_vitb14_pretrain.pth'
                path.parent.mkdir(parents=True)
                path.write_bytes(b'fixture checkpoint')
                with patch.dict(os.environ, {'TORCH_HOME': str(hub), 'SCMR_AD_HUB_DIR': str(hub)}):
                    self.assertEqual(configured_hub_dir(torch), hub)
                    self.assertEqual(Path(checkpoint_candidate()['path']), path)
        finally:
            torch.hub.set_dir(previous)

    def test_m3dm_valid_zero_z_and_invalid_mask(self):
        # Plane with valid transformed Z=0 and holes; reference requires explicit foreground.
        y,x=np.mgrid[:64,:64].astype(np.float32)
        xyz=np.stack((x*.001,y*.001,(x-32)*.0002),axis=-1)
        xyz[10:13,10:13] = np.nan
        mask=np.ones((64,64),bool); mask[:5]=False; mask[:,0:4]=False; mask[20:27,30:36]=False
        for size in (56, 64, 112):
            fg=cv2.resize(mask.astype(np.uint8),(size,size),interpolation=cv2.INTER_NEAREST).astype(bool)
            a,d=m3dm_normal_image(xyz,mask,output_size=size,radius=2)
            b,v,_=normal_image_fp64(xyz,fg,2,device=DEVICE,native_foreground=mask)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(d['native_valid_foreground_normal_fraction'],float(v.sum()/max(1,fg.sum())))

    def test_mvtec_normal_image(self):
        rng=np.random.default_rng(42)
        for h,w in ((80,80),(128,128),(37,53),(64,64)):
            y,x=np.mgrid[:h,:w].astype(np.float32)
            xyz=np.stack((x*.001,y*.001,1+0.001*np.sin(x*.1)+0.001*np.cos(y*.2)),axis=-1)
            xyz[rng.random((h,w))<.06]=0
            xyz[2:5,4:7]=np.nan
            fg=rng.random((56,56))>.12
            a,v,_=normal_image(xyz,fg,2)
            b,u,_=normal_image_fp64(xyz,fg,2,device=DEVICE)
            np.testing.assert_array_equal(v,u)
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-7)
            # The GPU port must preserve the input at float16 boundary as well.
            np.testing.assert_array_equal(a.astype(np.float16),b.astype(np.float16))

    def test_alignment(self):
        rng=np.random.default_rng(42)
        f=stored_grid_resizer(DEVICE)
        for p in (.2,.5,.9,1.0):
            feat=rng.normal(size=(40,40,1536)).astype(np.float16).astype(np.float32)
            mask=rng.random((40,40))<p
            a,v=resize_masked_features(feat,mask)
            b,u=f(feat.astype(np.float16),mask)
            np.testing.assert_array_equal(v,u)
            np.testing.assert_array_equal(a,b)
            c,w=f(feat,mask)
            np.testing.assert_array_equal(a,c)
            np.testing.assert_array_equal(v,w)

    def test_block9_exact(self):
        class B(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.blocks=torch.nn.ModuleList([torch.nn.Linear(768,768) for _ in range(12)]); self.norm=torch.nn.LayerNorm(768); self.num_register_tokens=2
            def prepare_tokens_with_masks(self,x): return x
        torch.manual_seed(42); b=B().to(DEVICE).eval(); x=torch.randn(1,8,768,device=DEVICE)
        with torch.no_grad():
            y=x; ref=None
            for i,block in enumerate(b.blocks):
                y=block(y)
                if i==8: ref=b.norm(y)[:,3:,:]
            observed=block9_patch_tokens(b,x)
            self.assertTrue(torch.equal(ref,observed))

    def test_paper_evaluation_receipt_and_cir(self):
        fix=Fixture(methodName='test_method_scores_cir_map_sharing_and_resume_binding'); fix.setUp()
        try:
            fix.freeze_fixture()
            receipt=paper224.evaluate_and_save(fix.case,fix.dataset,'bagel',1)
            self.assertEqual(receipt['schema'],'SCMR_AD_PAPER_CFM99_EVALUATION_V1')
            rows=json.loads((fix.case/'metrics.json').read_text())['metrics']
            self.assertTrue(all(x['protocol']==paper224.PROTOCOL for x in rows))
            by={x['method']:x for x in rows}
            self.assertEqual(by['CIR']['I_AUROC_pct'],0.0)
            self.assertEqual(by['UMR']['I_AUROC_pct'],100.0)
            self.assertEqual(by['CIR']['P_AUROC_pct'],by['UMR']['P_AUROC_pct'])
            self.assertEqual(by['CIR']['AUPRO_30_pct'],by['UMR']['AUPRO_30_pct'])
            self.assertEqual(paper224.validate_evaluation(fix.case,fix.dataset,'bagel',1),receipt)
        finally: fix.tearDown()

if __name__=='__main__':
    if '--cuda' in sys.argv:
        sys.argv.remove('--cuda'); DEVICE='cuda:0'
        if not torch.cuda.is_available(): raise RuntimeError('CUDA self-test requested but CUDA unavailable')
    torch.set_num_threads(2)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(V11Numerics)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful(): print('PASS_A09_6B_V1_1_'+DEVICE.upper().replace(':','_'))
    raise SystemExit(0 if result.wasSuccessful() else 1)
