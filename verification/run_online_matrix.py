"""Benchmark and validate all 30 exported support states using one GPU, one process at a time.

Run from the candidate repository root. The 'zip' order uses release online.py as
distributed. The 'paper' order calls the same predictor with three complete passes.
The two result directories are separate. An interrupted case restarts from its
beginning. A committed case is only skipped after hashes and outputs are verified.
"""

from pathlib import Path
from datetime import datetime, timezone
import argparse, fcntl, importlib.metadata, json, math, os, shlex, subprocess, sys, uuid
import numpy as np
from compare_results import SIZES, sha, load, save, require

HERE = Path(__file__).resolve().parent
PARTS = (
    "raw_input_io_and_rgb_preprocess_ms",
    "geometry_preprocess_ms",
    "rgb_dino_forward_ms",
    "geometry_depth_normal_dino_ms",
    "alignment_ms",
    "retrieval_and_scoring_ms",
)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, obj):
    tmp = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(
        json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(p)


def hashfiles(folder, files):
    data = {}
    for nm in files:
        p = folder / nm
        require(p.resolve() == p and p.is_file(), f"Expected a regular local file: {p}")
        data[nm] = sha(p)
    return data


def stats(rows):
    """Pool raw per-query timings so each measured sample has the same weight."""
    v = np.array([float(r["raw_to_prediction_ms"]) for r in rows], np.float64)
    result = dict(
        timed_predictions=len(rows),
        mean_ms=float(v.mean()),
        p50_ms=float(np.median(v)),
        p95_ms=float(np.percentile(v, 95)),
        fps=1000 / float(v.mean()),
        peak_gpu_allocated_mib=max(int(r["peak_gpu_allocated_bytes"]) for r in rows) / 1048576,
        peak_gpu_reserved_mib=max(int(r["peak_gpu_reserved_bytes"]) for r in rows) / 1048576,
    )
    for k in PARTS:
        result[k] = float(np.mean([float(r[k]) for r in rows]))
    result["other_ms"] = result["mean_ms"] - sum(result[k] for k in PARTS)
    return result


def verify(case, d, c, k, order):
    """Align output arrays by image ID and verify every repeat against benchmark scores."""
    n = SIZES[c]
    report = read(d / "summary.json")
    for key, value in dict(
        status="PASS",
        dataset="mvtec3d",
        category=c,
        shot=k,
        seed=42,
        images=n,
        timed_predictions=n * 3,
        warmup_predictions=2,
        repeats=3,
        state_unchanged=True,
        test_feature_cache_used=False,
        reference_compared=True,
        different_umr_pixels=0,
    ).items():
        require(report.get(key) == value, f"Bad {key} in {d}")
    require(
        report["max_cir_error"] <= 1e-7 and report["max_umr_score_error"] <= 1e-7,
        "Online score outside release tolerance",
    )
    rows = load(d / "timing.csv")
    require(len(rows) == 3 * n, "Timing row count")
    with np.load(d / "online_predictions.npz", allow_pickle=False) as z:
        ids = z["image_ids"].tolist()
        cir = z["image_scores"]
        umr = z["g20_scores"]
        maps = z["pixel_maps"]
    require(
        len(ids) == len(set(ids)) == n
        and maps.shape == (n, 32, 32)
        and cir.shape == umr.shape == (n,),
        "Malformed online prediction",
    )
    with np.load(case / "predictions.npz", allow_pickle=False) as z:
        order_map = {u: i for i, u in enumerate(z["image_ids"].tolist())}
        require(len(order_map) == n and set(order_map) == set(ids), "Reference identities differ")
        idx = [order_map[u] for u in ids]
        require(
            np.array_equal(maps, z["m2j_pixel_maps"][idx])
            and np.array_equal(maps, z["g20_pixel_maps"][idx]),
            "Online maps differ",
        )
    ref = load(case / "image_scores.csv")
    reference = {(r["image_id"], r["method_name"]): float(r["image_score"]) for r in ref}
    require(len(reference) == len(ref) == n * 4, "Reference score count")
    actual = {u: (float(cir[i]), float(umr[i])) for i, u in enumerate(ids)}
    err = [
        max(abs(actual[u][j] - reference[u, m]) for u in ids) for j, m in enumerate(("CIR", "UMR"))
    ]
    require(
        max(err) <= 1e-7 and err == [report["max_cir_error"], report["max_umr_score_error"]],
        "Score mismatch",
    )
    measured = [(r["image_id"], int(r["repeat"])) for r in rows]
    expect = (
        [(u, r) for u in ids for r in (1, 2, 3)]
        if order == "zip"
        else [(u, r) for r in (1, 2, 3) for u in ids]
    )
    require(measured == expect, "Unexpected pass order, duplicates or missing images")
    for r in rows:
        require(
            r["category"] == c
            and int(r["shot"]) == k
            and r["seed"] == "42"
            and r["dino_forwards"] == "3"
            and r["query_retrieval_passes"] == "4"
            and r["feature_cache_used"] == "False",
            "Prediction contract",
        )
        require(
            (float(r["image_score"]), float(r["g20_score"])) == actual[r["image_id"]],
            "Repeated scores differ",
        )
        for col in (*PARTS, "raw_to_prediction_ms", "wall_ms"):
            require(math.isfinite(float(r[col])) and float(r[col]) >= 0, "Invalid timing")
        require(
            float(r["raw_to_prediction_ms"]) > 0
            and int(r["peak_gpu_reserved_bytes"]) >= int(r["peak_gpu_allocated_bytes"]) > 0,
            "Invalid peak/time",
        )
    measured = stats(rows)
    for key in ("mean_ms", "p50_ms", "p95_ms"):
        require(
            abs(measured[key] - report["timing"]["raw_to_prediction_ms"][key]) < 1e-10,
            "Timing summary mismatch",
        )
    require(measured["peak_gpu_allocated_mib"] == report["peak_gpu_allocated_mib"], "Peak mismatch")
    item = dict(
        category=c,
        shot=k,
        order=order,
        images=n,
        max_cir_error=err[0],
        max_umr_error=err[1],
        different_pixels=0,
        **measured,
    )
    return rows, item


def run(a):
    """Run one protocol and commit results one case at a time after validation."""
    repo = Path.cwd().resolve()
    data = a.dataset_root.resolve(strict=True)
    hub = a.hub_dir.resolve(strict=True)
    mv = a.mvtec.resolve(strict=True)
    out = a.output.resolve()
    for parent in (repo, data, hub, mv):
        require(
            not out.is_relative_to(parent) and not parent.is_relative_to(out),
            "Use separate results and source directories",
        )
    require(not a.output.is_symlink(), "No symlink outputs")
    require(
        (repo / "online.py").is_file()
        and (repo / "release/src/scmr_ad/deployment/predictor.py").is_file(),
        "Run from extracted root",
    )
    summary = read(mv / "summary.json")
    meta = read(mv / "run_metadata.json")
    cfg = meta["configuration"]
    expect = {(c, k) for c in SIZES for k in (1, 2, 4)}
    require(
        summary["status"] == "PASS"
        and summary["all_requested_cases_passed"]
        and len(summary["results"]) == 30
        and {(s["category"], s["shot"]) for s in summary["results"] if s["status"] == "PASS"}
        == expect,
        "Complete MVTec result required",
    )
    require(
        cfg["export_online_state"]
        and cfg["seed"] == 42
        and cfg["dataset_root"] == str(data)
        and cfg["hub_dir"] == str(hub),
        "Wrong inputs",
    )
    for relative, value in meta["package_files"].items():
        require(sha(repo / "release/src" / relative) == value, "Source differs: " + relative)
    program = repo / "online.py" if a.order == "zip" else HERE / "online_full_passes.py"
    signature = dict(
        order=a.order,
        code=sha(program),
        runner=sha(Path(__file__).resolve()),
        helpers=sha(HERE / "compare_results.py"),
        mvtec_run=meta["signature"],
        device=a.device,
        torch_threads=4,
        passes=3,
        warmup=2,
        environment={
            n: importlib.metadata.version(n)
            for n in (
                "torch",
                "torchvision",
                "numpy",
                "xformers",
                "tifffile",
                "opencv-python-headless",
            )
        },
    )
    if out.exists():
        require(
            a.resume and read(out / "benchmark.json") == signature,
            "New output or matching --resume required",
        )
    else:
        require(not a.resume, "--resume requires existing output")
        out.mkdir(parents=True)
        write(out / "benchmark.json", signature)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    staging = out / ".incomplete"
    require(not staging.is_symlink(), "Unexpected symlink")
    staging.mkdir(exist_ok=True)
    results = []
    all_rows = []
    env = dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("PYTHONPATH", None)
    for c, k in [(c, k) for c in SIZES for k in (1, 2, 4)]:
        name = f"{c}_k{k}_seed42"
        case = mv / "cases" / name
        state = case / "online_state"
        dest = out / name
        require(
            case.resolve() == case and state.resolve() == state and dest.resolve() == dest,
            "Unexpected symbolic link",
        )
        print("CASE", len(results) + 1, name, datetime.now(timezone.utc).isoformat(), flush=True)
        manifest = read(state / "manifest.json")
        require(
            not manifest["test_data_used_for_state"]
            and manifest["case"] == dict(category=c, dataset="mvtec3d", seed=42, shot=k)
            and manifest["support_files"] == [f"{i:03d}.png" for i in range(k)],
            "State identity",
        )
        held = hashfiles(state, [p.name for p in state.iterdir() if p.is_file()])
        for nm, r in manifest["files"].items():
            require(held[nm] == r["sha256"], "State changed")
        for x in read(case / "input_inventory.json")["files"]:
            p = Path(x["path"])
            require(
                p.resolve().is_relative_to(data)
                and p.stat().st_size == x["bytes"]
                and p.stat().st_mtime_ns == x["mtime_ns"],
                "Raw inputs changed",
            )
        pred = read(case / "prediction_receipt.json")["outputs"]
        require(hashfiles(case, pred) == pred, "Offline results changed")
        inputs = dict(case=name, state=held, reference=pred, signature=signature)
        if not dest.exists():
            attempt = staging / (name + "_" + uuid.uuid4().hex)
            command = [
                sys.executable,
                "-B",
                str(program),
                "--dataset-root",
                str(data),
                "--hub-dir",
                str(hub),
                "--device",
                a.device,
                "--state-dir",
                str(state),
                "--reference-case",
                str(case),
                "--output",
                str(attempt),
                "--repeats",
                "3",
                "--warmup",
                "2",
                "--torch-threads",
                "4",
            ]
            print("COMMAND", shlex.join(command), flush=True)
            subprocess.run(command, cwd=repo, env=env, check=True)
            require(
                held == hashfiles(state, [p.name for p in state.iterdir() if p.is_file()]),
                "State modified",
            )
            rows, record = verify(case, attempt, c, k, a.order)
            outputs = hashfiles(attempt, ["timing.csv", "summary.json", "online_predictions.npz"])
            write(attempt / "proof.json", dict(inputs=inputs, outputs=outputs))
            attempt.rename(dest)
        else:
            require(a.resume, "Existing case")
            proof = read(dest / "proof.json")
            require(
                proof["inputs"] == inputs
                and hashfiles(dest, ["timing.csv", "summary.json", "online_predictions.npz"])
                == proof["outputs"],
                "Case changed",
            )
            rows, record = verify(case, dest, c, k, a.order)
            print("REUSED", name, flush=True)
        results.append(record)
        all_rows.extend(rows)
        write(
            out / "progress.json",
            dict(
                completed_cases=len(results),
                requested_cases=30,
                completed_predictions=len(all_rows),
                last=name,
            ),
        )
        print(
            "VERIFIED",
            name,
            record["mean_ms"],
            record["max_cir_error"],
            record["max_umr_error"],
            flush=True,
        )
    require(len(all_rows) == 10773, "Invalid total")
    pooled = []
    perpass = []
    for k in (1, 2, 4):
        rs = [r for r in all_rows if r["shot"] == str(k)]
        require(len(rs) == 3591, "Shot count")
        pooled.append(dict(order=a.order, shot=k, **stats(rs)))
        for rep in (1, 2, 3):
            g = [r for r in rs if r["repeat"] == str(rep)]
            require(len(g) == len({r["image_id"] for r in g}) == 1197, "Pass count")
            perpass.append(dict(order=a.order, shot=k, repeat=rep, **stats(g)))
    for nm, rows in [
        ("by_case", results),
        ("by_shot", pooled),
        ("by_repeat", perpass),
        ("timing_all", all_rows),
    ]:
        save(out / (nm + ".csv"), rows)
    write(
        out / "matrix.json",
        dict(
            status="PASS",
            order=a.order,
            cases=len(results),
            timed=len(all_rows),
            max_cir_error=max(x["max_cir_error"] for x in results),
            max_umr_error=max(x["max_umr_error"] for x in results),
            different_pixels=sum(x["different_pixels"] for x in results),
            by_shot=pooled,
        ),
    )
    print("PASS_ONLINE_MATRIX", a.order, len(all_rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset-root", "hub-dir", "mvtec", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--order", required=True, choices=("zip", "paper"))
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
