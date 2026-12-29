"""Load the unchanged MVTec 3D-AD evaluator shipped with this release.

Only import resolution is scoped to private module objects. No evaluator source
is patched, and no similarly named module elsewhere on sys.path is reused.
"""
from __future__ import annotations

import builtins
import inspect
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import types

import numpy as np

from ..prediction import package_versions
from ..util import check, digest, sha


ARCHIVE_SHA256 = "e954d5c46cbee537d0704b67a3efc301d3931238483597dbb328b238e967a990"
OFFICIAL_URL = "https://www.mydrive.ch/shares/45924/9ce7a138c69bbd4c8d648b72151f839d/download/428846918-1643297332/evaluation_code.tar.xz"
MODULE_NAMES = ("generic_util", "pro_curve_util", "roc_curve_util", "evaluate_experiment")
LIMITS = (0.30, 0.10, 0.05, 0.01)
PRO_KEYS = ("AUPRO_30_pct", "AUPRO_10_pct", "AUPRO_05_pct", "AUPRO_01_pct")


def bundled_archive() -> Path:
    return Path(__file__).resolve().parents[1] / "resources/evaluation_code.tar.xz"


def _extract(archive: Path, runtime_dir: Path):
    check(sha(archive) == ARCHIVE_SHA256, "Bundled official evaluator archive hash mismatch")
    target = Path(runtime_dir) / "official_evaluation" / ARCHIVE_SHA256
    check(not target.is_symlink(), "Official source directory may not be a symlink")
    target.mkdir(parents=True, exist_ok=True)
    target = target.resolve()
    hashes = {}
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        check(sum(m.size for m in members) <= 30_000_000, "Unexpected official archive size")
        for member in members:
            name = PurePosixPath(member.name)
            check(not name.is_absolute() and ".." not in name.parts,
                  f"Unsafe official archive member: {member.name}")
            if member.isdir():
                continue
            check(member.isfile(), f"Nonregular official archive member: {member.name}")
            check(str(name) not in hashes, "Duplicate official source member")
            path = target.joinpath(*name.parts)
            check(path.resolve().is_relative_to(target), "Official member escapes runtime directory")
            check(not path.is_symlink(), "Official member may not be a symlink")
            with tar.extractfile(member) as stream:
                data = stream.read()
            hashes[str(name)] = digest(data)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                check(path.is_file() and sha(path) == hashes[str(name)],
                      f"Previously extracted official source changed: {path}")
            else:
                fd, tmp_name = tempfile.mkstemp(prefix=".source-", dir=path.parent)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(tmp_name, path)
                finally:
                    if os.path.exists(tmp_name):
                        os.unlink(tmp_name)
    check(all(p.relative_to(target).as_posix() in hashes for p in target.rglob("*.py")),
          "Unexpected Python source in official extraction")
    matches = [p.parent for p in target.rglob("evaluate_experiment.py")
               if all((p.parent / (name + ".py")).is_file() for name in MODULE_NAMES)]
    check(len(matches) == 1, "Expected exactly one official evaluator source directory")
    return matches[0], hashes


def official_modules(runtime_dir: Path, *, include_file_api: bool = True):
    """Return original vendor functions, without changing sys.path/sys.modules.

    ``include_file_api=False`` supports CPU-only numerical tests of the original
    PRO/ROC functions without importing its TIFF file I/O dependency.
    """
    archive = bundled_archive()
    source, hashes = _extract(archive, Path(runtime_dir))
    modules = {}
    original_import = builtins.__import__

    def scoped_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in MODULE_NAMES:
            return load(name)
        return original_import(name, globals, locals, fromlist, level)

    def load(name):
        if name in modules:
            return modules[name]
        path = source / (name + ".py")
        module = types.ModuleType("scmr_ad.evaluation._vendor_" + ARCHIVE_SHA256[:12] + "." + name)
        module.__file__ = str(path)
        module.__package__ = "scmr_ad.evaluation._vendor_" + ARCHIVE_SHA256[:12]
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": scoped_import}
        modules[name] = module
        try:
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        except BaseException:
            modules.pop(name, None)
            raise
        return module

    for name in MODULE_NAMES if include_file_api else MODULE_NAMES[:3]:
        load(name)
    functions = {
        "compute_pro": modules["pro_curve_util"].compute_pro,
        "trapezoid": modules["generic_util"].trapezoid,
        "compute_classification_roc": modules["roc_curve_util"].compute_classification_roc,
    }
    inspect.signature(functions["compute_pro"]).bind(anomaly_maps=[], ground_truth_maps=[])
    inspect.signature(functions["trapezoid"]).bind([], [], x_max=0.3)
    inspect.signature(functions["compute_classification_roc"]).bind(
        anomaly_maps=[], scoring_function=np.max, ground_truth_labels=[])
    if include_file_api:
        functions.update({
            "parse_dataset_files": modules["evaluate_experiment"].parse_dataset_files,
            "calculate_au_pro_au_roc": modules["evaluate_experiment"].calculate_au_pro_au_roc,
        })
        inspect.signature(functions["parse_dataset_files"]).bind("bagel", "dataset", "predictions")
        inspect.signature(functions["calculate_au_pro_au_roc"]).bind([], [], 0.3)
    info = {
        "official_archive_sha256": ARCHIVE_SHA256,
        "official_download_url": OFFICIAL_URL,
        "vendor": "MVTec Software GmbH, MVTec 3D-AD evaluation code (2021)",
        "source_members_sha256": hashes,
        "source_unmodified": True,
        "import_isolation": "private module objects; unchanged source and mathematics",
        "signatures": {name: str(inspect.signature(func)) for name, func in functions.items()},
        "versions": package_versions(("numpy", "scipy", "torch", "scikit-learn", "tifffile", "Pillow")),
    }
    return functions, info


def integrate(curve, trapezoid):
    x, y = curve
    check(len(x) == len(y) and len(x) > 1, "Invalid official PRO curve")
    result = {key: float(trapezoid(x, y, x_max=limit) / limit * 100.0)
              for key, limit in zip(PRO_KEYS, LIMITS)}
    check(all(np.isfinite(value) and -1e-6 <= value <= 100.000001
              for value in result.values()), "Invalid official PRO integral")
    return result
