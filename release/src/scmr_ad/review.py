"""Small ZIP/TXT review exports of committed results and failure logs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

from .util import write_json

MAX_FILE = 2 * 1024 * 1024
MAX_TOTAL = 32 * 1024 * 1024
LOG_TAIL = 512 * 1024
TEXT_SUFFIXES = {".json", ".csv", ".log", ".txt"}


def _safe(path, root):
    if not path.is_relative_to(root):
        return False
    for part in (path, *path.parents):
        if part.is_symlink():
            return False
        if part == root:
            break
    return path.is_file()


def _candidates(output):
    for name in ("summary.json", "run_metadata.json", "metrics_all.csv"):
        yield output / name
    cases = output / "cases"
    if cases.is_symlink() or not cases.is_dir():
        return
    for case in sorted(cases.iterdir()):
        if case.is_symlink() or not case.is_dir():
            continue
        # Direct case metadata includes frozen prediction/evaluation receipts.
        for path in sorted(case.iterdir()):
            if path.suffix.lower() in TEXT_SUFFIXES:
                yield path
        scratch = case / "scratch"
        if scratch.is_symlink() or not scratch.is_dir():
            continue
        for name in ("OWNER.json", "capture_provenance.json"):
            yield scratch / name
        # This fixed-depth layout excludes data views, cache, raw shards and models.
        report_root = scratch / "reports"
        if not report_root.is_symlink() and report_root.is_dir():
            for path in sorted(report_root.glob("*/*/*.json")):
                yield path
        methods = case / "evaluation_methods"
        if not methods.is_symlink() and methods.is_dir():
            yield from sorted(methods.glob("*.json"))


def export_review(output):
    """Export small text evidence only; no GPU/data read or metric recomputation."""
    output = Path(output).absolute()
    review = output / "review"
    if output.is_symlink() or review.is_symlink():
        raise RuntimeError("Review output must not be a symlink")
    review.mkdir(parents=True, exist_ok=True)
    records, skipped, payloads = [], [], []
    total = 0
    for path in dict.fromkeys(_candidates(output)):
        name = path.relative_to(output).as_posix()
        if not _safe(path, output):
            if path.exists() or path.is_symlink():
                skipped.append({"path": name, "reason": "not_a_regular_owned_text_file"})
            continue
        size = path.stat().st_size
        is_log = path.suffix.lower() == ".log"
        if size > MAX_FILE and not is_log:
            skipped.append({"path": name, "reason": "file_size_limit", "bytes": size})
            continue
        with path.open("rb") as stream:
            if is_log and size > LOG_TAIL:
                stream.seek(-LOG_TAIL, os.SEEK_END)
                data = b"[LOG TAIL ONLY: earlier bytes omitted]\n" + stream.read(LOG_TAIL)
                mode = "log_tail"
            else:
                data = stream.read(MAX_FILE + 1)
                mode = "complete"
        if len(data) > MAX_FILE or total + len(data) > MAX_TOTAL:
            skipped.append({"path": name, "reason": "export_size_limit", "bytes": size})
            continue
        total += len(data)
        payloads.append((name, data))
        records.append({"path": name, "original_bytes": size, "exported_bytes": len(data),
                        "mode": mode, "exported_sha256": hashlib.sha256(data).hexdigest()})
    manifest = {
        "schema": "SCMR_AD_REVIEW_EXPORT_V1", "status": "EXPORTED",
        "purpose": "Result and troubleshooting evidence; experiment status is in summary.json",
        "source_output": str(output), "files": records, "skipped": skipped,
        "excluded": ["images", "model_weights", "bundles", "predictions_npz", "raw_capture", "cache"],
        "note": "run.log appends attempts; case_failure.json may describe an earlier attempt. Use summary.json and case_summary.json for the latest validated outcome.",
    }
    manifest_data = (json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10)).encode("utf-8")
    payloads.insert(0, ("EXPORT_MANIFEST.json", manifest_data))
    paths = {"zip": review / "analysis.zip", "txt": review / "analysis.txt"}
    for path in paths.values():
        if path.is_symlink():
            raise RuntimeError("Review output file must not be a symlink: " + str(path))
    fd, temporary = tempfile.mkstemp(prefix="analysis-", suffix=".zip.tmp", dir=review)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, data in payloads:
                archive.writestr(name, data)
        os.replace(temporary, paths["zip"])
    finally:
        Path(temporary).unlink(missing_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="analysis-", suffix=".txt.tmp", dir=review)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write("SCMR-AD EXPERIMENT REVIEW\n")
            for name, data in payloads:
                stream.write("\n" + "=" * 72 + "\nFILE: " + name + "\n" + "=" * 72 + "\n")
                stream.write(data.decode("utf-8-sig", errors="replace"))
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, paths["txt"])
    finally:
        Path(temporary).unlink(missing_ok=True)
    write_json(review / "export_manifest.json", manifest)
    return {name: str(path) for name, path in paths.items()}
