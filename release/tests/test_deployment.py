"""Self-contained synthetic tests of the final online integration (no model load)."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mmvad.methods.m2f.bank_builder import dilate_one
from scmr_ad.deployment.state import export_state
from scmr_ad.deployment.predictor import SCMRADPredictor, _verify_state_files
from scmr_ad.deployment.provenance import verify_scoring_source
from scmr_ad.deployment.integration import ensure_case_state
from scmr_ad.deployment.alignment import alignment_torch
from scmr_ad.capture import capture_paths

CATEGORY = "bagel"
GRID = 32
PIDS = np.asarray(
    [r * GRID + c for r in range(12, 20) for c in range(12, 20)],
    dtype=np.int32,
)
COMMON = np.zeros((GRID, GRID), dtype=bool)
COMMON.reshape(-1)[PIDS] = True


def _make_case(root: Path, shot: int, seed: int = 20261208):
    rng = np.random.default_rng(seed + shot)
    selected = [f"{i:03d}.png" for i in range(shot)]
    support_rgb, support_geo = [], []
    support_group_id, support_view_id, support_angle, support_patch_id = [], [], [], []
    support_records = []
    (root / "support" / "rgb").mkdir(parents=True, exist_ok=True)
    (root / "query" / "rgb").mkdir(parents=True, exist_ok=True)

    for sidx, filename in enumerate(selected):
        group = f"{CATEGORY}/train/good/{filename}"
        for angle in (0, 90, 180, 270):
            raw = np.zeros((GRID, GRID, 768), dtype=np.float32)
            ring = dilate_one(COMMON) & ~COMMON
            raw[ring] = rng.normal(size=(int(ring.sum()), 768)).astype(np.float32)
            common_features = rng.normal(size=(len(PIDS), 768)).astype(np.float32)
            geo_features = rng.normal(size=(len(PIDS), 1536)).astype(np.float32)
            raw.reshape(-1, 768)[PIDS] = common_features
            raw_mask = dilate_one(COMMON)
            shard_name = f"support_{sidx:02d}_{angle:03d}.npz"
            np.savez_compressed(root / "support" / "rgb" / shard_name, features=raw, mask=raw_mask)
            support_rgb.append(common_features)
            support_geo.append(geo_features)
            support_group_id.extend([group] * len(PIDS))
            support_view_id.extend([f"{group}|{angle}"] * len(PIDS))
            support_angle.extend([angle] * len(PIDS))
            support_patch_id.extend(PIDS.tolist())
            support_records.append({
                "branch": "rgb", "split": "train", "source_id": group,
                "angle": angle, "path": f"support/rgb/{shard_name}",
            })

    query_rgb, query_geo, query_image_id, query_patch_id = [], [], [], []
    query_masks = []
    query_records = []
    manifest_rows = []
    for qidx in range(2):
        image_id = f"{CATEGORY}/test/good/query_{qidx:03d}.png"
        raw = np.zeros((GRID, GRID, 768), dtype=np.float32)
        ring = dilate_one(COMMON) & ~COMMON
        raw[ring] = rng.normal(size=(int(ring.sum()), 768)).astype(np.float32)
        qcommon = rng.normal(size=(len(PIDS), 768)).astype(np.float32)
        qgeo = rng.normal(size=(len(PIDS), 1536)).astype(np.float32)
        raw.reshape(-1, 768)[PIDS] = qcommon
        shard_name = f"query_{qidx:03d}.npz"
        np.savez_compressed(root / "query" / "rgb" / shard_name, features=raw, mask=dilate_one(COMMON))
        query_rgb.append(qcommon)
        query_geo.append(qgeo)
        query_image_id.extend([image_id] * len(PIDS))
        query_patch_id.extend(PIDS.tolist())
        query_masks.append(COMMON.copy())
        query_records.append({
            "branch": "rgb", "split": "test", "image_id": image_id,
            "path": f"query/rgb/{shard_name}",
        })
        manifest_rows.append({"image_id": image_id})

    meta = {
        "version": "G521_PAIRED_FEATURE_BUNDLE_V2",
        "sam_enabled": False,
        "layer_offsets": [4],
        "one_based_block": 9,
        "common_grid": [32, 32],
        "k_shots": shot,
        "support_files": selected,
        "strict_k_protocol": {
            "query_features_rebuilt_under_k_specific_state": True,
            "test_gt_used_for_fit": False,
            "depth_encoding_state_fit_input_files": selected,
            "scalar_depth_state_fit_input_files": selected,
        },
    }
    bundle_path = root / f"{CATEGORY}_k{shot}_synthetic_bundle.npz"
    np.savez_compressed(
        bundle_path,
        support_rgb=np.concatenate(support_rgb).astype(np.float32),
        support_geo=np.concatenate(support_geo).astype(np.float32),
        support_group_id=np.asarray(support_group_id, dtype="U"),
        support_view_id=np.asarray(support_view_id, dtype="U"),
        support_angle=np.asarray(support_angle, dtype=np.int32),
        support_patch_id=np.asarray(support_patch_id, dtype=np.int32),
        query_rgb=np.concatenate(query_rgb).astype(np.float32),
        query_geo=np.concatenate(query_geo).astype(np.float32),
        query_image_id=np.asarray(query_image_id, dtype="U"),
        query_patch_id=np.asarray(query_patch_id, dtype=np.int32),
        query_masks=np.stack(query_masks).astype(bool),
        query_image_manifest_json=np.asarray(json.dumps(manifest_rows)),
        metadata_json=np.asarray(json.dumps(meta)),
    )
    capture_manifest = root / "capture_manifest.json"
    capture_manifest.write_text(json.dumps({
        "category": CATEGORY,
        "support_records": support_records,
        "query_records": query_records,
    }, indent=2), encoding="utf-8")
    return bundle_path, capture_manifest

def _sig(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def _make_support_only_inputs(root: Path, shot: int):
    bundle, capture = _make_case(root, shot)
    with np.load(bundle, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata_json"].item()))
        support = {k: np.asarray(z[k]) for k in (
            "support_rgb", "support_geo", "support_group_id", "support_view_id",
            "support_angle", "support_patch_id",
        )}
    support_bundle = root / f"{CATEGORY}_k{shot}_support_only.npz"
    np.savez_compressed(support_bundle, **support, metadata_json=np.asarray(json.dumps(meta)))

    capture_data = json.loads(capture.read_text())
    capture_data["query_records"] = []
    capture.write_text(json.dumps(capture_data, indent=2))

    selected = [f"{i:03d}.png" for i in range(shot)]
    depth_state = {
        "orientation_sign": 1.0,
        "value_low": -0.5,
        "value_high": 0.5,
        "q_low": 2.0,
        "q_high": 98.0,
    }
    scalar_state = {
        "value_low": -0.5,
        "value_high": 0.5,
        "q_low": 2.0,
        "q_high": 98.0,
        "orientation_sign": 1.0,
        "background_fill": 0.0,
        "per_query_centering": False,
    }
    depth_record = {
        "input_files": selected,
        "input_count": shot,
        "state_signature": _sig(depth_state),
        "state": depth_state,
    }
    scalar_record = {
        "variant": "plane_black",
        "input_files": selected,
        "input_count": shot,
        "state": scalar_state,
    }
    scalar_payload = {
        "variant": "plane_black",
        **scalar_state,
        "support_only_fit": True,
    }
    provider_meta = {
        "depth_state": {
            "variant": "plane_black",
            "signature": _sig(scalar_payload),
            "support_only_fit": True,
        },
        "grid_size": 40,
        "input_size": 560,
        "depth_normal_weight": 0.5,
        "normal_radius": 2,
    }
    depth_receipt = root / "depth_state_receipt.json"
    depth_receipt.write_text(json.dumps({
        "shot": shot,
        "support_files": selected,
        "depth_encoding_state_fit": depth_record,
        "scalar_depth_state_fit": scalar_record,
        "provider_meta": provider_meta,
    }, indent=2))
    runtime_receipt = root / "runtime_receipt.json"
    runtime_receipt.write_text(json.dumps({
        "test_gt_used_for_fit": False,
        "test_labels_used_for_fit": False,
        "depth_encoding_state_fit": depth_record,
        "scalar_depth_state_fit": scalar_record,
        "source_hashes": [],
        "config": {"profile": "m4_rgb_depth_global_mean"},
        "dino_checkpoint_candidate": {},
        "dino_runtime_load_audit": {},
    }, indent=2))
    return support_bundle, capture, depth_receipt

class DeploymentTests(unittest.TestCase):
    def test_frozen_source(self):
        self.assertTrue(verify_scoring_source().is_file())

    def test_support_only_export_all_shots(self):
        for shot in (1,2,4):
            with self.subTest(shot=shot), tempfile.TemporaryDirectory() as td:
                root=Path(td)
                bundle,capture,receipt=_make_support_only_inputs(root,shot)
                # The input NPZ and capture manifest contain no query fields.
                with np.load(bundle,allow_pickle=False) as z:
                    self.assertFalse(any(k.startswith('query_') for k in z.files))
                out=root/'state'
                manifest=export_state(bundle_path=bundle,capture_manifest_path=capture,
                    depth_state_receipt_path=receipt,category=CATEGORY,shot=shot,seed=42,output_dir=out)
                self.assertEqual(manifest['bank_rows'],256*shot)
                self.assertEqual(manifest['geometry_rows'],256*shot)
                self.assertFalse(manifest['test_data_used_for_state'])
                _verify_state_files(out,manifest)
                with (out/'calibration.json').open('a') as f:f.write(' ')
                with self.assertRaises(RuntimeError):_verify_state_files(out,manifest)

    def test_export_hook_resume_after_cleanup(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);case=root/'case'; paths=capture_paths(case,CATEGORY,1)
            raw=Path(paths['raw_capture_dir']);raw.mkdir(parents=True)
            bundle,capture,receipt=_make_support_only_inputs(raw,1)
            dest=Path(paths['bundle']);dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(bundle,dest)
            reports=Path(paths['receipt_dir']);reports.mkdir(parents=True)
            for file in (receipt,receipt.with_name('runtime_receipt.json')):shutil.move(file,reports/file.name)
            shutil.copy2(capture,paths['capture_manifest_copy'])
            first=ensure_case_state(case,CATEGORY,1,42)
            shutil.rmtree(raw)
            second=ensure_case_state(case,CATEGORY,1,42)
            self.assertEqual(first,second)

    def test_online_alignment_matches_frozen_reference(self):
        import torch,cv2
        from scmr_ad_frontend.accelerated import TorchResizer
        from scmr_ad_frontend.alignment import resize_masked_features
        from scmr_ad_frontend.entries import combine_depth_normal_flats
        torch.set_num_threads(2)
        rng=np.random.default_rng(42)
        rgb=rng.normal(size=(1024,768)).astype(np.float32)
        depth=rng.normal(size=(1600,768)).astype(np.float32)
        normal=rng.normal(size=(1600,768)).astype(np.float32)
        mask=rng.random((64,64))>.25
        fake=SimpleNamespace(_cv2=cv2,_combine_depth_normal_flats=combine_depth_normal_flats,depth_normal_weight=.5)
        res=TorchResizer(torch,'cpu')
        out=alignment_torch(fake,torch.from_numpy(rgb),depth,normal,mask,True,res)
        rgrid=rgb.reshape(32,32,768).astype(np.float16).astype(np.float32)
        geo=combine_depth_normal_flats(depth,normal,.5).reshape(40,40,1536).astype(np.float16).astype(np.float32)
        rm=cv2.resize(mask.astype(np.uint8),(32,32),interpolation=cv2.INTER_NEAREST).astype(bool)
        gm=cv2.resize(mask.astype(np.uint8),(40,40),interpolation=cv2.INTER_NEAREST).astype(bool)
        grid,gmask=resize_masked_features(geo,gm,(32,32))
        common=rm&gmask;ids=np.flatnonzero(common.reshape(-1)).astype(np.int16)
        expected=(rgrid,grid,rm,gmask,common,ids,rgrid.reshape(-1,768)[ids],grid.reshape(-1,1536)[ids].astype(np.float16).astype(np.float32))
        for a,b in zip(out,expected):np.testing.assert_array_equal(a,b)
        self.assertIsNone(alignment_torch(fake,torch.from_numpy(rgb),depth,normal,mask,False,res)[1])

    def test_cpu_score_core_unchanged(self):
        rng=np.random.default_rng(804)
        p=SCMRADPredictor.__new__(SCMRADPredictor)
        p.rgb_bank=rng.normal(size=(96,768)).astype(np.float32)
        p.geometry_bank=rng.normal(size=(96,1536)).astype(np.float32)
        p.image_calibrators={k:{'median':.2,'scale':.05,'negative_slope':.02} for k in ('rgb','geometry')}
        p.pixel_calibrators={k:{'median':.1,'scale':.05,'negative_slope':.02} for k in ('rgb','geometry')}
        rgb=rng.normal(size=(32,32,768)).astype(np.float32);common=np.zeros((32,32),bool);common[8:24,8:24]=True
        rgbmask=np.zeros((32,32),bool);rgbmask[5:27,5:27]=True;ids=np.flatnonzero(common.reshape(-1)).astype(np.int16)
        qr=rgb.reshape(-1,768)[ids].astype(np.float16).astype(np.float32);qg=rng.normal(size=(len(ids),1536)).astype(np.float16).astype(np.float32)
        a,ga,ra=p._score_aligned(query_rgb=qr,query_geo=qg,patch_ids=ids,common_mask=common,rgb_grid=rgb,rgb_mask32=rgbmask)
        b,gb,rb=p._score_aligned(query_rgb=qr,query_geo=qg,patch_ids=ids,common_mask=common,rgb_grid=rgb,rgb_mask32=rgbmask)
        self.assertEqual(a['core_image_score'],b['core_image_score']);self.assertEqual(ga,gb)
        np.testing.assert_array_equal(a['pixel_map'],b['pixel_map']);np.testing.assert_array_equal(ra,rb)
        self.assertTrue(np.isfinite(a['core_image_score']))

if __name__=='__main__': unittest.main()

class MacroTests(unittest.TestCase):
    def test_macro_is_category_weighted(self):
        import csv
        from scmr_ad.runtime import aggregate_results
        from scmr_ad.util import write_json,write_csv
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for category,value in [('bagel',60.),('foam',80.)]:
                case=root/'cases'/f'{category}_k1_seed42';case.mkdir(parents=True)
                write_json(case/'case_summary.json',{'status':'PASS'})
                rows=[{'category':category,'shot':1,'method':method,**{k:value for k in ('I_AUROC_pct','P_AUROC_pct','AUPRO_30_pct','AUPRO_10_pct','AUPRO_05_pct','AUPRO_01_pct')}} for method in ('E0','BBMA','UMR','CIR')]
                write_csv(case/'metrics.csv',rows)
            self.assertEqual(aggregate_results(root,[('bagel',1),('foam',1)]),8)
            with (root/'macro_by_shot_stage.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),4)
            self.assertTrue(all(float(r['I_AUROC_pct'])==70 and int(r['categories'])==2 for r in rows))
            aggregate_results(root,[])
            self.assertFalse((root/'macro_by_shot_stage.csv').exists())
