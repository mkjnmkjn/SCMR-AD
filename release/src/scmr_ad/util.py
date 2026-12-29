from __future__ import annotations
import csv, hashlib, io, json, os, tempfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def digest(b): return hashlib.sha256(b).hexdigest()

def check(c, msg):
    if not c: raise RuntimeError(msg)

def write_json(p, d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+p.name+'-', suffix='.tmp', dir=p.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(d, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write(chr(10)); f.flush(); os.fsync(f.fileno())
        os.replace(name, p)
    finally:
        if os.path.exists(name): os.unlink(name)

def write_csv(p, rows):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    fd, name = tempfile.mkstemp(prefix='.'+p.name+'-', suffix='.tmp', dir=p.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            f.flush(); os.fsync(f.fileno())
        os.replace(name,p)
    finally:
        if os.path.exists(name): os.unlink(name)

def csv_data(b): return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
