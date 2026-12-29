"""Contracts for the fixed First-K experiment. No ground truth is read here."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile

import numpy as np

from beta_scoring import MAIN_BETAS, budget, make_bank, prepare_case, score_cir, _digest
from mmvad.methods.m2f.bank_builder import F10, F20, fixed_budget_banks
from scmr_ad.prediction import object_sha
from scmr_ad.runtime import CATEGORIES, dataset_inventory, read_json
from scmr_ad.util import check, sha, write_json

PROTOCOL = "SCMR_MVTEC3D_224_CFM99_V1"
METRICS = ("I_AUROC_pct", "P_AUROC_pct", "AUPRO_30_pct",
           "AUPRO_10_pct", "AUPRO_05_pct", "AUPRO_01_pct")
SIZES = dict(zip(CATEGORIES, (110, 108, 159, 131, 130, 100, 132, 114, 101, 112)))
SCHEMA = "SCMR_AD_BBMA_BETA6_V1"
KEYS = ("image_ids", "image_scores", "umr_image_scores", "pixel_maps",
        "common_masks", "valid_masks")


def tag(beta):
    check(beta in MAIN_BETAS, "Unsupported beta")
    return f"{beta:.2f}"


def identical(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def raw_inventory(root, category):
    """Bind every selected RGB and XYZ file by content as well as path and stat."""
    inv = dataset_inventory(root, category, 1)
    rows = inv["files"]
    check(len(rows) == 2 * (1 + SIZES[category]), "Unexpected number of raw inputs")
    check(rows[0]["image_id"] == f"{category}/train/good/000.png", "Not First-K")
    ids = [row["image_id"] for row in rows[2::2]]
    check(len(ids) == len(set(ids)), "Repeated query")
    for row in rows:
        p = Path(row["path"])
        row["sha256"] = sha(p)
        st = p.stat()
        check((st.st_size, st.st_mtime_ns) == (row["bytes"], row["mtime_ns"]),
              f"Input changed while hashing: {p}")
    return dict(files=rows, sha256=object_sha(rows), stat_signature=inv["sha256"],
                query_ids=ids, support_id=rows[0]["image_id"])


def enforce(path, value):
    """Never adopt an existing record made with a different binding."""
    if path.exists():
        check(read_json(path) == value, f"Binding mismatch: {path}. Use a fresh output.")
    else:
        write_json(path, value)


def commit(path, binding, payload):
    body = {"schema": SCHEMA, "binding": binding, "payload": payload}
    write_json(path, {**body, "sha256": object_sha(body)})


def restore(path, binding):
    receipt = read_json(path)
    checksum = receipt.pop("sha256")
    check(receipt.get("schema") == SCHEMA and receipt.get("binding") == binding
          and object_sha(receipt) == checksum, f"Invalid checkpoint or wrong inputs: {path}")
    return receipt["payload"]


def save_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".staging-")
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(tmp).unlink(missing_ok=True)


def inspect_prediction(arrays, ids):
    check(set(arrays) == set(KEYS), "Unexpected prediction keys")
    n = len(ids)
    check(arrays["image_ids"].tolist() == ids and len(set(ids)) == n, "ID mismatch")
    for key, dtype in (("image_scores", np.float64), ("umr_image_scores", np.float64),
                       ("pixel_maps", np.float16), ("common_masks", bool), ("valid_masks", bool)):
        a = arrays[key]
        shape = (n,) if key.endswith("scores") else (n, 32, 32)
        check(a.dtype == dtype and a.shape == shape and np.isfinite(a).all(),
              f"Bad dtype, shape or values: {key}")
    core, valid = arrays["common_masks"], arrays["valid_masks"]
    ring = valid & ~core
    check(np.all(~core | valid) and ring.any(), "Missing boundary queries")
    # The only map in the NPZ is UMR's float16 output; CIR changes only the scalar readout.
    pixels = arrays["pixel_maps"]
    check(np.all(pixels[~valid] == np.float16(-.02)), "Background value changed")
    return dict(array_sha256={key: _digest(arrays[key]) for key in KEYS},
                ring_queries=int(ring.sum()), images_with_ring=int(ring.any(axis=(1, 2)).sum()),
                ring_responses_sha256=_digest(pixels[ring]),
                pixel_map_for={"UMR": "pixel_maps", "CIR": "pixel_maps"})


def calibration(case):
    return {"image": case.image_calibrators, "pixel": case.pixel_calibrators,
            "folds": list(case.calibration_audit)}


def inspect_case(case):
    c = case.category
    n, m = len(case.old), len(case.ring)
    plans = [budget(n, m, b) for b in MAIN_BETAS]
    for plan in plans:
        check(plan["status"] == "FEASIBLE",
              f"INSUFFICIENT_RING: {c}, {plan}, shortfall={plan['n_required'] - m}")
    cal = calibration(case)
    check(len(cal["folds"]) == 4 and all(
        f["excluded_rot4_angles"] == [0, 90, 180, 270]
        and f["same_source_canonical_leakage_rows"] == 0 for f in cal["folds"]),
        "Invalid spatial holdout")
    banks, details = fixed_budget_banks(case.old, case.ring, category=c, shot=1,
                                        seed=42, sample_seed=0)
    # Independently regenerate both permutations and audit the actual selected prefixes.
    seed = details[F20]["selection_seed"]
    rng = np.random.default_rng(seed)
    core, ring = rng.permutation(n), rng.permutation(m)
    check(len(set(core)) == n and len(set(ring)) == m, "Sampling with replacement")
    metas = {}
    for b in MAIN_BETAS:
        bank, meta = make_bank(case.old, case.ring, c, b)
        r = int(round(n * b))
        check(meta["core_indices_sha256"] == _digest(core[:n-r].astype("<i8"))
              and meta["ring_indices_sha256"] == _digest(ring[:r].astype("<i8"))
              and meta["selection_seed"] == seed and len(bank) == n,
              "Selection does not follow the common permutations")
        if b in (.10, .20):
            target = banks[F10 if b == .10 else F20]
            check(identical(bank, target) and np.array_equal(bank, target),
                  f"Original bank mismatch: {c}, beta={b}")
        metas[tag(b)] = meta
    return dict(category=c, shot=1, seed=42, sample_seed=0, query_ids=list(case.ids),
                support_ids=sorted(set(case.bundle["support_group_id"].astype(str).tolist())),
                N_core=n, M_ring=m, M_over_N=m/n, plans=metas,
                core_sha256=_digest(case.old), ring_sha256=_digest(case.ring),
                geometry_sha256=_digest(case.geometry), calibration=cal,
                calibration_sha256=object_sha(cal), nested_without_replacement=True,
                original_banks_sha256={"F10": _digest(banks[F10]), "F20": _digest(banks[F20])})


def freeze_all(folder, binding, capture, inventory, note):
    """Score only the missing levels. Call before opening evaluation inputs."""
    plan_path = folder / "support.json"
    case = None
    if plan_path.exists():
        plan = restore(plan_path, binding)
    else:
        case = prepare_case(Path(capture["bundle"]), Path(capture["capture_manifest"]),
                            binding["category"])
        plan = inspect_case(case)
        commit(plan_path, binding, plan)
    check(set(plan["query_ids"]) == set(inventory["query_ids"])
          and len(plan["query_ids"]) == len(inventory["query_ids"])
          and plan["support_ids"] == [inventory["support_id"]], "Capture identity mismatch")
    frozen = {}
    for beta in MAIN_BETAS:
        key = tag(beta)
        dest = folder / key
        receipt = dest / "frozen.json"
        path = dest / "prediction.npz"
        signature = dict(binding, beta=key, support_sha256=sha(plan_path), method="CIR")
        if receipt.exists():
            info = restore(receipt, signature)
            check(info["file_sha256"] == sha(path), f"Frozen NPZ changed: {path}")
            note("reuse_prediction", beta=key)
        else:
            note("retrieve", beta=key)
            if case is None:
                case = prepare_case(Path(capture["bundle"]), Path(capture["capture_manifest"]),
                                    binding["category"])
                check(inspect_case(case) == plan, "Support, calibration or features changed")
            arrays, meta = score_cir(case, beta)
            check(all(meta[k] == v for k, v in plan["plans"][key].items())
                  and _digest(case.geometry) == plan["geometry_sha256"]
                  and object_sha(calibration(case)) == plan["calibration_sha256"],
                  "Unexpected bank or calibration mutation")
            audit = inspect_prediction(arrays, plan["query_ids"])
            save_npz(path, arrays)
            info = dict(meta=meta, audit=audit, file_sha256=sha(path),
                        calibration_sha256=plan["calibration_sha256"])
            commit(receipt, signature, info)
            note("prediction_frozen", beta=key)
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        check(inspect_prediction(arrays, plan["query_ids"]) == info["audit"]
              and info["meta"]["geometry_sha256"] == plan["geometry_sha256"]
              and info["calibration_sha256"] == plan["calibration_sha256"]
              and all(info["meta"][k] == v for k, v in plan["plans"][key].items()),
              f"Prediction audit mismatch: {key}")
        frozen[key] = arrays
    for a in frozen.values():
        for k in ("image_ids", "common_masks", "valid_masks"):
            check(identical(a[k], frozen["0.20"][k]), f"Beta-dependent {k}")
    return plan, frozen

