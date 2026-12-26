"""Append-only transaction journal. Each row commits a manifest and a lossless payload."""
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import zlib

import numpy as np
import torch

from bc.artifacts import ROOT, digest

MIB = 1024**2
RESERVE = 512*MIB
ENVELOPE = 3*1024*MIB


def space(path, pending=0, *, campaign=False):
    """Allow for the DB, a transaction journal, and a reserved filesystem margin."""
    path = Path(path).resolve()
    base = path if path.is_dir() else path.parent
    current = path.stat().st_size if path.is_file() else 0
    free = shutil.disk_usage(base).free
    needed = RESERVE + max(16*MIB + 3*pending, ENVELOPE-current if campaign else 0)
    if free < needed:
        raise OSError(28, f'insufficient space: need {needed}, free {free}. Resume on larger storage.')
    return dict(free_bytes=free, required_free_bytes=needed, reserved_bytes=RESERVE)


def pack(arrays=None, **info):
    """NPZ without pickles. JSON stores only irregular world/summary metadata."""
    arrays = {} if arrays is None else arrays
    if any(np.asarray(x).dtype.hasobject for x in arrays.values()):
        raise TypeError('object arrays are forbidden')
    raw = json.dumps(info, allow_nan=False, separators=(',', ':')).encode()
    out = io.BytesIO()
    np.savez_compressed(out, details=np.frombuffer(raw, np.uint8), **arrays)
    return out.getvalue()


def unpack(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return ({k: archive[k] for k in archive.files if k != 'details'},
                json.loads(archive['details'].tobytes()))


def checkpoint(payload):
    buf = io.BytesIO()
    torch.save(payload, buf)
    return zlib.compress(buf.getvalue(), level=3)


def restore(blob):
    return torch.load(io.BytesIO(zlib.decompress(blob)), map_location='cpu', weights_only=True)


def receipt(previous, key, meta, body):
    return digest([previous, key, meta, hashlib.sha256(body).hexdigest()])


class Journal:
    """One writer. Event order is the incremental manifest. A key can be committed once."""
    def __init__(self, db, path):
        self.db, self.path = db, path
        self.index = {}
        self.head = '0'*64
        if db.execute('PRAGMA integrity_check').fetchone() != ('ok',):
            raise ValueError('database integrity failure')
        for seq, key, header, body, link in db.execute('SELECT * FROM evidence ORDER BY seq'):
            meta = json.loads(header)
            if seq != len(self.index)+1 or link != receipt(self.head, key, meta, body):
                raise ValueError(f'broken evidence chain at {key}')
            self.head = link
            self.index[key] = (meta, link)

    def meta(self, key):
        return self.index[key][0]

    def link(self, key):
        return self.index[key][1]

    def read(self, key):
        if key not in self.index:
            raise ValueError(f'missing event {key}')
        seq, header, body, link = self.db.execute(
            'SELECT seq,header,body,link FROM evidence WHERE name=?', (key,)).fetchone()
        prev = self.db.execute('SELECT link FROM evidence WHERE seq=?', (seq-1,)).fetchone()
        if (receipt(prev[0] if prev else '0'*64, key, json.loads(header), body) != link
                or link != self.link(key)):
            raise ValueError(f'corrupt event {key}')
        return body

    def add(self, key, meta, body=b''):
        header = json.dumps(meta, separators=(',', ':'), allow_nan=False)
        if key in self.index:
            raise ValueError(f'duplicate event {key}')
        space(self.path, len(body)+len(header))
        link = receipt(self.head, key, meta, body)
        # SQLite rolls back an uncommitted write on crash or ENOSPC.
        with self.db:
            self.db.execute('INSERT INTO evidence VALUES (?,?,?,?,?)',
                            (len(self.index)+1, key, header, body, link))
        self.index[key] = (json.loads(header), link)
        self.head = link
        return link


@contextmanager
def journal(path, manifest=None, *, create=False, writable=False, expected_head=None):
    path = Path(path).resolve()
    if path == ROOT or ROOT in path.parents or not path.parent.is_dir():
        raise ValueError('use an external path with an existing parent')
    if create:
        if not manifest or not writable:
            raise ValueError('a new campaign needs its manifest')
        space(path)
        path.touch(mode=0o600, exist_ok=False)
    mode = 'rw' if writable else 'ro'
    db = sqlite3.connect(path.as_uri() + '?mode=' + mode, uri=True, timeout=2)
    try:
        if writable:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('PRAGMA journal_mode=DELETE')
            db.execute('PRAGMA locking_mode=EXCLUSIVE')
            db.execute('BEGIN EXCLUSIVE')
            db.commit()
        if create:
            db.execute('CREATE TABLE evidence(seq INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, '
                       'header TEXT NOT NULL, body BLOB NOT NULL, link TEXT NOT NULL)')
        log = Journal(db, path)
        if create:
            log.add('manifest', manifest)
        if 'manifest' not in log.index or (manifest and digest(log.meta('manifest')) != digest(manifest)):
            raise ValueError('manifest, runtime, dataset or source mismatch')
        if expected_head is not None and expected_head != log.head:
            raise ValueError('unexpected journal head')
        yield log
    finally:
        db.close()
