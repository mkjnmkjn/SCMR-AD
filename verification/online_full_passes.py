"""Time three full traversals of one MVTec case with the unmodified SCMR-AD predictor.
Run from the extracted project root. The offline reference is read after prediction.
The original online.py is separately benchmarked and is never overwritten.
"""

import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path

for k, v in [("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"), ("OPENBLAS_NUM_THREADS", "1")]:
    os.environ.setdefault(k, v)


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def frozen(state):
    return {p.name: digest(p) for p in sorted(state.iterdir()) if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state-dir", "dataset-root", "hub-dir", "output", "reference-case"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3, choices=(3,))
    parser.add_argument("--warmup", type=int, default=2, choices=(2,))
    a = parser.parse_args()
    src = (Path.cwd() / "release/src").resolve(strict=True)
    sys.path.insert(0, str(src))
    import numpy as np, torch
    from scmr_ad.deployment.predictor import SCMRADPredictor
    from scmr_ad.core import METHODS, MAP_KEYS
    from scmr_ad.prediction import load_predictions, validate_prediction
    from scmr_ad.runtime import _project_imports

    torch.set_num_threads(a.torch_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    state = a.state_dir.resolve(strict=True)
    dataset = a.dataset_root.resolve(strict=True)
    hub = a.hub_dir.resolve(strict=True)
    case = a.reference_case.resolve(strict=True)
    out = a.output.resolve()
    check(state == case / "online_state", "Reference mismatch")
    for root in (state, dataset, hub, case, src):
        check(
            not out.is_relative_to(root) and not root.is_relative_to(out),
            "Separate output required",
        )
    out.mkdir(parents=True, exist_ok=False)
    before = frozen(state)
    model = SCMRADPredictor.load(
        state_dir=state, hub_dir=hub, rgb_root=dataset, xyz_root=dataset, device=a.device
    )
    pairs = list(model.list_test_samples())
    check(len(pairs) > 0, "Empty test set")
    for _ in range(a.warmup):
        model.predict_one(*pairs[0])
    rows = []
    first = {}
    for rep in range(1, a.repeats + 1):
        seen = set()
        for step, pair in enumerate(pairs, 1):
            torch.cuda.synchronize(model.device)
            torch.cuda.reset_peak_memory_stats(model.device)
            start = time.perf_counter()
            result = model.predict_one(*pair)
            torch.cuda.synchronize(model.device)
            wall = (time.perf_counter() - start) * 1000
            peak = int(torch.cuda.max_memory_allocated(model.device))
            reserved = int(torch.cuda.max_memory_reserved(model.device))
            uid = result["image_id"]
            score = result["image_score"]
            umr = result["g20_image_score_audit_only"]
            pixels = result["pixel_map"]
            check(
                uid not in seen
                and pixels.shape == (32, 32)
                and np.isfinite(pixels).all()
                and np.isfinite([score, umr]).all(),
                "Invalid prediction",
            )
            seen.add(uid)
            check(
                not result["feature_cache_used"]
                and result["dino_forwards"] == 3
                and result["query_retrieval_passes"] == 4,
                "Unexpected computation path",
            )
            if rep == 1:
                first[uid] = (score, umr, pixels.copy())
            else:
                check(
                    (score, umr) == first[uid][:2] and np.array_equal(pixels, first[uid][2]),
                    "Nonrepeatable prediction " + uid,
                )
            rec = dict(
                category=model.category,
                shot=model.shot,
                seed=model.seed,
                image_id=uid,
                repeat=rep,
                image_score=score,
                g20_score=umr,
                wall_ms=wall,
                dino_forwards=result["dino_forwards"],
                query_retrieval_passes=result["query_retrieval_passes"],
                feature_cache_used=result["feature_cache_used"],
                peak_gpu_allocated_bytes=peak,
                peak_gpu_reserved_bytes=reserved,
            )
            rec.update(
                {
                    key.removesuffix("_seconds") + "_ms": float(v) * 1000
                    for key, v in result["timing"].items()
                }
            )
            rows.append(rec)
            if step % 25 == 0 or step == len(pairs):
                print("PASS_ORDER", model.category, model.shot, rep, step, len(pairs), flush=True)
        check(seen == set(first), "Different query identities on repeat")
    # Read the benchmark output only after ALL model calls have finished.
    validate_prediction(case, model.category, model.shot, model.seed)
    maps, ids, scores = load_predictions(case, model.category, model.shot, model.seed)
    check(
        len(first) == len(ids) == len(pairs) and set(first) == set(ids),
        "Different query identities",
    )
    ref = {
        uid: (
            float(scores[METHODS[3]][i]),
            float(scores[METHODS[2]][i]),
            maps[MAP_KEYS[METHODS[3]]][i],
        )
        for i, uid in enumerate(ids)
    }
    max_cir = max(abs(val[0] - ref[uid][0]) for uid, val in first.items())
    max_umr = max(abs(val[1] - ref[uid][1]) for uid, val in first.items())
    pixels_differ = (
        sum(int(np.count_nonzero(val[2] != ref[uid][2])) for uid, val in first.items()) * a.repeats
    )
    after = frozen(state)
    ok = before == after and max_cir <= 1e-7 and max_umr <= 1e-7 and pixels_differ == 0
    with (out / "timing.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        out / "online_predictions.npz",
        image_ids=np.asarray(list(first)),
        image_scores=np.asarray([v[0] for v in first.values()], dtype=np.float64),
        g20_scores=np.asarray([v[1] for v in first.values()], dtype=np.float64),
        pixel_maps=np.asarray([v[2] for v in first.values()], dtype=np.float16),
    )
    times = {}
    for col in (k for k in rows[0] if k.endswith("_ms")):
        arr = np.asarray([r[col] for r in rows], dtype=np.float64)
        check(np.isfinite(arr).all() and (arr >= 0).all(), "Invalid times")
        times[col] = dict(
            mean_ms=float(arr.mean()),
            p50_ms=float(np.median(arr)),
            p95_ms=float(np.percentile(arr, 95)),
        )
    report = dict(
        status="PASS" if ok else "FAILED_PARITY_OR_STATE_MUTATION",
        dataset="mvtec3d",
        category=model.category,
        shot=model.shot,
        seed=model.seed,
        images=len(ids),
        timed_predictions=len(rows),
        warmup_predictions=a.warmup,
        repeats=a.repeats,
        device=torch.cuda.get_device_name(model.device),
        state_unchanged=before == after,
        test_feature_cache_used=False,
        reference_compared=True,
        max_cir_error=max_cir,
        max_umr_score_error=max_umr,
        different_umr_pixels=pixels_differ,
        peak_gpu_allocated_mib=max(r["peak_gpu_allocated_bytes"] for r in rows) / 1048576,
        peak_gpu_reserved_mib=max(r["peak_gpu_reserved_bytes"] for r in rows) / 1048576,
        timing=times,
        equivalent_sequential_fps=1000 / times["raw_to_prediction_ms"]["mean_ms"],
        order="three_complete_sweeps_per_case",
        warmup_policy="first_pair_twice",
        references_loaded_after_inference=True,
        torch_threads=torch.get_num_threads(),
        predictor_sha256=digest(src / "scmr_ad/deployment/predictor.py"),
        wrapper_sha256=digest(Path(__file__)),
    )
    (out / "module_origins.json").write_text(json.dumps(_project_imports(), indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], model.category, model.shot, times["raw_to_prediction_ms"], flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
