"""Verify the frozen scoring source and immutable deployment state."""
from pathlib import Path
import hashlib
import json

MANIFEST = Path(__file__).with_name("source_manifest.json")
SRC = Path(__file__).resolve().parents[2]
EXPECTED_SHA = "2400a26d28f1a80cd477ce57464dc51968ac985c9058de37b73d4dc132a0d040"

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_scoring_source():
    if sha256(MANIFEST) != EXPECTED_SHA:
        raise RuntimeError("Frozen scoring manifest changed")
    for row in json.loads(MANIFEST.read_text())["files"]:
        path = SRC / row["path"]
        if not path.is_file() or sha256(path) != row["sha256"]:
            raise RuntimeError("Frozen scoring source changed: " + str(path))
    return MANIFEST
