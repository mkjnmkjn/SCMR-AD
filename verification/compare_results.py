"""Compare newly generated SCMR-AD scalar results with frozen RC5 reference tables.

Uses only Python 3.10+ standard library. This tool never invokes the model or
writes to either result tree. Each row keeps the original decimal strings.
Timing is checked separately, since wall-clock measurements are observations.
"""

from __future__ import annotations
import argparse, csv, hashlib, json, math, statistics
from pathlib import Path

FIELDS = (
    "I_AUROC_pct",
    "P_AUROC_pct",
    "AUPRO_30_pct",
    "AUPRO_10_pct",
    "AUPRO_05_pct",
    "AUPRO_01_pct",
)
SIZES = dict(
    bagel=110,
    cable_gland=108,
    carrot=159,
    cookie=131,
    dowel=130,
    foam=100,
    peach=132,
    potato=114,
    rope=101,
    tire=112,
)
EYE = (
    "CandyCane",
    "ChocolateCookie",
    "ChocolatePraline",
    "Confetto",
    "GummyBear",
    "HazelnutTruffle",
    "LicoriceSandwich",
    "Lollipop",
    "Marshmallow",
    "PeppermintCandy",
)
BETA = ("0.00", "0.05", "0.10", "0.15", "0.20", "0.24")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(
            reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
            f"Duplicate column: {f}",
        )
        records = list(reader)
        require(
            records and all(None not in r and None not in r.values() for r in records),
            f"Malformed rows: {f}",
        )
        return records


def save(f, rows):
    with f.open("w", encoding="utf-8-sig", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def index(rows, key, expect, filename):
    keyed = {key(r): r for r in rows}
    require(len(keyed) == len(rows), f"Duplicate case: {filename}")
    require(
        set(keyed) == set(expect),
        f"Unexpected or missing rows: {filename} {set(keyed)^set(expect)}",
    )
    return keyed


def check_range(row, fields=FIELDS):
    for m in fields:
        v = float(row[m])
        require(math.isfinite(v) and 0 <= v <= 100, f"Invalid {m}: {row}")


def compare(repo: Path, kind: str, new: Path, out: Path):
    """Join each category, shot and stage before checking unrounded scores and means."""
    beta = kind == "beta6"
    eye = kind == "eyecandies"
    cats = EYE if eye else tuple(SIZES)
    stages = ("IDR" if eye else "E0", "BBMA", "UMR", "CIR")
    levels = (
        [("1", "CIR", b) for b in BETA]
        if beta
        else [(k, s, "") for k in ("1", "2", "4") for s in stages]
    )
    cases = [(c, *lev) for lev in levels for c in cats]
    prefix = repo / "docs" / ("beta" if beta else "reproduction")
    names = (
        ("metrics_by_category.csv", "macro_10.csv")
        if beta
        else ("metrics_all.csv", "macro_by_shot_stage.csv")
    )
    refs = [prefix / (n if beta else f"{kind}_{n}") for n in names]
    actual = [new / n for n in names]
    require(
        all(p.resolve() != q.resolve() for p, q in zip(refs, actual)),
        "Inputs must be independent of references",
    )
    require(
        not out.resolve().is_relative_to(new.resolve())
        and not out.resolve().is_relative_to(repo.resolve()),
        "Choose a separate report folder outside both inputs",
    )
    out.mkdir(parents=True, exist_ok=True)
    key = lambda r: (r["category"], r["shot"], r.get("stage", r.get("method")), r.get("beta", ""))
    macro_key = lambda r: (r["shot"], r.get("stage", r.get("method")), r.get("beta", ""))
    differences = []
    macro_errors = []
    a, b = [index(load(f), key, cases, f) for f in (refs[0], actual[0])]
    am, bm = [index(load(f), macro_key, levels, f) for f in (refs[1], actual[1])]
    hashes = {
        n: dict(measured=sha(p), reference=sha(q), file_equal=sha(p) == sha(q))
        for n, p, q in zip(names, actual, refs)
    }
    for idx in cases:
        c, k, s, be = idx
        for row in (a[idx], b[idx]):
            check_range(row)
            require(row["seed"] == "42", f"Seed mismatch: {idx}")
            if not eye:
                require(
                    int(row["n_images"]) == SIZES[c]
                    and row["protocol"] == "SCMR_MVTEC3D_224_CFM99_V1",
                    f"Protocol mismatch: {idx}",
                )
                if not beta:
                    require(int(row["evaluated_pairs"]) == SIZES[c], f"Pair count: {idx}")
                else:
                    require(
                        row["sample_seed"] == "0" and row["status"] == "PASS",
                        f"Beta metadata: {idx}",
                    )
            else:
                require(
                    row["rgb_view"] == "4" and row["dataset"] == "eyecandies",
                    f"View mismatch: {idx}",
                )
        for field in ("method", "method_id", "beta_actual"):
            require(a[idx].get(field) == b[idx].get(field), f"Metadata disagreement: {field} {idx}")
        if not beta and s == "CIR":
            require(
                all(float(b[idx][m]) == float(b[c, k, "UMR", ""][m]) for m in FIELDS[1:]),
                f"CIR/UMR localization disagreement: {idx}",
            )
    for bank, macro in ((a, am), (b, bm)):
        for lev in levels:
            row = macro[lev]
            check_range(row)
            require(
                int(row["categories"]) == 10 and row["dataset"] == ("mvtec3d" if beta else kind),
                f"Bad macro metadata: {lev}",
            )
            for field in FIELDS:
                vals = [float(bank[(cat, *lev)][field]) for cat in cats]
                err = abs(statistics.fmean(vals) - float(row[field]))
                macro_errors.append(err)
                require(err <= 1e-12, f"Group mean mismatch: {lev}/{field}/{err}")
    for domain, idxs, before, after in (("category", cases, a, b), ("macro", levels, am, bm)):
        for idx in idxs:
            c, k, s, be = idx if domain == "category" else ("ALL", *idx)
            for name in FIELDS:
                ref = before[idx][name]
                cur = after[idx][name]
                diff = float(cur) - float(ref)
                differences.append(
                    dict(
                        experiment=kind,
                        scope=domain,
                        category=c,
                        shot=k,
                        stage=s,
                        beta=be,
                        metric=name,
                        reference=ref,
                        measured=cur,
                        delta_pp=diff,
                        abs_pp=abs(diff),
                        exact=(diff == 0),
                        same_2dp=f"{float(cur):.2f}" == f"{float(ref):.2f}",
                    )
                )
    extra = {}
    if beta:
        for name in ("capacity.csv", "paired_delta_vs_default.csv"):
            ref = prefix / name
            act = new / name
            hashes[name] = dict(
                measured=sha(act), reference=sha(ref), file_equal=sha(ref) == sha(act)
            )
            refrows = load(ref)
            newrows = load(act)
            extra[name + "_cells_equal"] = refrows == newrows
        capacity = index(
            load(new / "capacity.csv"),
            lambda r: (r["category"], r["beta"]),
            [(c, be) for c in cats for be in BETA],
            "capacity",
        )
        for c in cats:
            for fld in (
                "N_core",
                "M_ring",
                "selection_seed",
                "geometry_sha256",
                "calibration_sha256",
            ):
                require(
                    len({capacity[c, be][fld] for be in BETA}) == 1,
                    f"Capacity invariant: {c}/{fld}",
                )
            for be in BETA:
                row = capacity[c, be]
                n = int(row["N_core"])
                m = int(row["M_ring"])
                r = int(round(n * float(be)))
                require(
                    int(row["n_required"]) == int(row["n_ring_selected"]) == r <= m
                    and int(row["n_core_kept"]) + r == n,
                    f"Budget: {c}/{be}",
                )
    save(out / f"{kind}_deltas.csv", differences)
    summary = dict(
        experiment=kind,
        category_rows=len(b),
        macro_rows=len(bm),
        metrics_per_row=len(FIELDS),
        max_fmean_roundoff_pp=max(macro_errors),
        table_sha256=hashes,
        auxiliary=extra,
    )
    for scope in ["category", "macro"]:
        subset = [q for q in differences if q["scope"] == scope]
        summary[scope] = dict(
            compared=len(subset),
            exact=sum(q["exact"] for q in subset),
            max_abs_pp=max(q["abs_pp"] for q in subset),
            different_2dp=sum(not q["same_2dp"] for q in subset),
        )
    summary["status"] = (
        "PASS"
        if all(r["exact"] for r in differences) and all(extra.values())
        else "REVIEW_DIFFERENCES"
    )
    (out / f"{kind}_compare.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    for name in ("mvtec3d", "eyecandies", "beta6"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    checked = []
    for name in ("mvtec3d", "eyecandies", "beta6"):
        if getattr(a, name):
            s = compare(a.repo, name, getattr(a, name), a.out)
            print(name, s["status"], s["category"], s["macro"])
            checked.append(s)
    if not checked:
        p.error("Specify at least one output directory")
    return 0 if all(q["status"] == "PASS" for q in checked) else 2


if __name__ == "__main__":
    raise SystemExit(main())
