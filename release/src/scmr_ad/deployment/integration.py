"""Export normal-only state while fresh capture support shards still exist."""
import json
from pathlib import Path
from .provenance import sha256, verify_scoring_source
from .predictor import _verify_state_files
from .state import export_state
from scmr_ad.capture import capture_paths


def ensure_case_state(case_dir, category, shot, seed=42):
    case_dir = Path(case_dir).resolve()
    out = case_dir / "online_state"
    paths = capture_paths(case_dir, category, shot)
    bundle = Path(paths["bundle"])
    capture = Path(paths["capture_manifest"])
    receipt = Path(paths["receipt_dir"]) / "depth_state_receipt.json"
    def expected_inputs():
        return {"feature_bundle_sha256": sha256(bundle),
                "capture_manifest_sha256": sha256(capture if capture.is_file() else Path(paths["capture_manifest_copy"])),
                "depth_state_receipt_sha256": sha256(receipt),
                "runtime_receipt_sha256": sha256(receipt.with_name("runtime_receipt.json")),
                "source_manifest_sha256": sha256(verify_scoring_source())}
    if out.exists():
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest.get("case") != {"dataset":"mvtec3d", "category":category,"shot":shot,"seed":seed}:
            raise RuntimeError("Deployment state identity mismatch")
        if manifest.get("inputs") != expected_inputs():
            raise RuntimeError("Deployment state belongs to different support capture")
        _verify_state_files(out, manifest)
        print("[ONLINE STATE REUSED]", out, flush=True)
        return manifest
    if not capture.is_file():
        raise RuntimeError("Support capture shards were cleaned; create a new run with --export-online-state")
    manifest = export_state(bundle_path=bundle, capture_manifest_path=capture,
                            depth_state_receipt_path=receipt, category=category,
                            shot=shot, seed=seed, output_dir=out)
    _verify_state_files(out, manifest)
    if manifest.get("inputs") != expected_inputs():
        raise RuntimeError("Deployment state capture binding mismatch")
    print("[ONLINE STATE EXPORTED]", out, flush=True)
    return manifest
