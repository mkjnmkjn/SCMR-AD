#!/usr/bin/env python3
"""Independently verify the small BBMA tables using only Python's standard library.

Run with a directory containing the four CSVs. Supply --predictions to check
the optional image-level CSV, query identity and score finiteness. No inference occurs.
"""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from statistics import fmean

GRID = ("0.00", "0.05", "0.10", "0.15", "0.20", "0.24")
COUNTS = {"bagel": 110, "cable_gland": 108, "carrot": 159, "cookie": 131, "dowel": 130,
          "foam": 100, "peach": 132, "potato": 114, "rope": 101, "tire": 112}
FIELDS = ("I_AUROC_pct", "P_AUROC_pct", "AUPRO_30_pct",
          "AUPRO_10_pct", "AUPRO_05_pct", "AUPRO_01_pct")
PROTOCOL = "SCMR_MVTEC3D_224_CFM99_V1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def by_case(rows):
    out = {(r["category"], r["beta"]): r for r in rows}
    require(len(out) == len(rows) == 60 and
            set(out) == {(c, b) for c in COUNTS for b in GRID}, "Incomplete or duplicate cases")
    return out


def verify(folder, predictions=None):
    measured = by_case(read(folder / "metrics_by_category.csv"))
    capacity = by_case(read(folder / "capacity.csv"))
    paired = by_case(read(folder / "paired_delta_vs_default.csv"))
    macro = read(folder / "macro_10.csv")
    require([r["beta"] for r in macro] == list(GRID), "Incorrect macro grid or order")
    for c, count in COUNTS.items():
        same = set()
        for b in GRID:
            r, p = measured[c, b], capacity[c, b]
            require(r["method"] == "CIR" and r["protocol"] == PROTOCOL and r["status"] == "PASS"
                    and int(r["n_images"]) == int(p["n_images"]) == count, "Method or population")
            require(all((x["shot"], x["seed"], x["sample_seed"]) == ("1", "42", "0")
                        for x in (r, p)), "Wrong protocol settings")
            n, m = int(p["N_core"]), int(p["M_ring"])
            selected = int(round(n * float(b)))
            seed = int.from_bytes(hashlib.sha256(f"G521_M2F_V1|{c}|1|42|0".encode()).digest()[:8],
                                  byteorder="little")
            require(n > 0 and m >= selected and p["status"] == "FEASIBLE"
                    and int(p["n_required"]) == int(p["n_ring_selected"]) == selected
                    and int(p["n_core_kept"]) + selected == n
                    and float(p["beta_actual"]) == float(r["beta_actual"]) == selected / n
                    and int(p["selection_seed"]) == seed, f"Invalid budget or seed at {c}, {b}")
            same.add((n, m, p["geometry_sha256"], p["calibration_sha256"]))
            for name in FIELDS:
                value = float(r[name])
                require(0 <= value <= 100, f"Invalid metric at {c}, {b}, {name}")
                delta = value - float(measured[c, "0.20"][name])
                require(paired[c, b]["reference_beta"] == "0.20" and
                        float(paired[c, b][name.replace("_pct", "_pp")]) == delta,
                        f"Wrong paired difference at {c}, {b}")
        require(len(same) == 1, f"Inconsistent support or calibration at {c}")
    audit = {}
    max_error = 0.0
    for row in macro:
        b = row["beta"]
        require(row["dataset"] == "mvtec3d" and row["protocol"] == PROTOCOL
                and row["method"] == "CIR" and (row["shot"], row["seed"], row["sample_seed"])
                == ("1", "42", "0") and int(row["categories"]) == len(COUNTS)
                and row["category_set"].split("|") == list(COUNTS)
                and int(row["n_images"]) == sum(COUNTS.values()), "Invalid macro identity")
        audit[b] = {}
        for name in FIELDS:
            values = [float(measured[c, b][name]) for c in COUNTS]
            avg = fmean(values)
            archived = float(row[name])
            # Accumulate explicitly so a host Python with compensated sum()
            # still reproduces the recorded Python 3.10 addition order.
            running = 0.0
            for value in values:
                running += value
            require(running/len(COUNTS) == archived, "Arithmetic mean mismatch")
            # Independent summation can differ in the final bits. The ordered
            # arithmetic mean above must also match exactly, without a tolerance.
            require(f"{avg:.2f}" == f"{archived:.2f}", "Display rounding mismatch")
            max_error = max(max_error, abs(avg - archived))
            audit[b][name] = f"{avg:.2f}"
    result = dict(status="PASS", cells=len(measured), macro_rows=len(macro),
                  ordered_means_exact=True, fmean_max_abs_pp=max_error, rounded_percent=audit)
    if predictions is not None:
        rows = read(predictions)
        ids = {(c, b): set() for c in COUNTS for b in GRID}
        for row in rows:
            c, b, uid = row["category"], row["beta"], row["image_id"]
            require(uid.startswith(c + "/test/") and uid not in ids[c, b], "Duplicate or invalid ID")
            require(row["support_id"] == c + "/train/good/000.png", "Support changed")
            require(all(Decimal(row[m]).is_finite() for m in ("CIR_score", "UMR_score")),
                    "Nonfinite score")
            ids[c, b].add(uid)
        for c in COUNTS:
            require(all(len(ids[c, b]) == COUNTS[c] and ids[c, b] == ids[c, "0.20"] for b in GRID),
                    "Inconsistent query set")
        require(len(rows) == 7182 and len({r["image_id"] for r in rows}) == 1197, "Wrong population")
        result.update(image_pairs=len(rows), unique_images=1197)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.predictions), indent=2))


if __name__ == "__main__":
    main()

