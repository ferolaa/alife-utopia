"""One writer, immutable scientific receipts, verified closed, segmented backups."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from bc.artifacts import ROOT, digest
from dagger.storage import Journal
from .frozen import file_sha
from .plan import config, require

LIMIT = config()['storage']
MIB = 1024**2


def external(path):
    p = Path(path).resolve()
    require(ROOT != p and ROOT not in p.parents, 'outputs must be outside repository')
    return p


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, chunks):
    """Create exclusively. An interrupted publication cannot replace an existing file."""
    path = external(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            for chunk in chunks:
                tmp.write(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, path)
            sync_dir(path.parent)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def put_json(path, data):
    publish(path, [json.dumps(data, allow_nan=False, sort_keys=True,
                              separators=(',', ':')).encode()+b'\n'])


def read_json(path):
    return json.loads(path.read_bytes())


def capacity(root, pending=0):
    """Bound primary files and their verified copies. Counts are decimal bytes."""
    root = external(root)
    live = sum(p.stat().st_size for p in root.glob('block-?.sqlite'))
    saved = sum(p.stat().st_size for p in root.glob('backup-?/part-*.bin'))
    cap = LIMIT['db_cap']
    require(saved <= cap and live <= cap, 'campaign size limit exceeded')
    remaining = 2*cap-live-saved
    temporary = max(LIMIT['temporary'], 16*MIB+3*pending)
    need = LIMIT['reserve']+temporary+remaining
    free = shutil.disk_usage(root).free
    if free < need or live + pending + (16384 if pending else 0) > cap:
        raise OSError(28, f'pause for space, free={free}, required={need}, used={live}')
    return dict(free=free, required=need, primary=live, backups=saved, remaining=remaining)


@contextmanager
def lock(root):
    root = external(root)
    with (root/'writer.lock').open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def database(root, block):
    require(type(block) is int and 0 <= block < 8, 'invalid block number')
    return external(root)/f'block-{block}.sqlite'


@contextmanager
def open_shard(path, manifest, *, write=False, expected=None):
    """New DB creation is atomic. Existing databases must bind to this exact manifest."""
    require(not Path(path).is_symlink(), 'symlink shard')
    path = external(path)
    if write and not path.exists():
        require(expected == 'new', 'explicit new block required')
        capacity(path.parent, 32768)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            new = Path(folder)/'new.sqlite'
            db = sqlite3.connect(new)
            try:
                db.execute('CREATE TABLE evidence(seq INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, '
                           'header TEXT NOT NULL, body BLOB NOT NULL, link TEXT NOT NULL)')
                Journal(db, new).add('manifest', manifest)
            finally:
                db.close()
            os.link(new, path)
            sync_dir(path.parent)
        expected = None
    elif write:
        require(expected and expected != 'new', 'supply the verified current head to resume')
    # SQLite needs write access to roll back a hot journal on crash recovery.
    rollback = path.with_name(path.name+'-journal').exists()
    mode = 'rw' if write or rollback else 'ro'
    db = sqlite3.connect(path.as_uri()+'?mode='+mode, uri=True, timeout=1)
    try:
        if write:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('PRAGMA journal_mode=DELETE')
            db.execute('PRAGMA locking_mode=EXCLUSIVE')
            db.execute('BEGIN EXCLUSIVE')
            db.commit()
            stats = capacity(path.parent)
            pages = (LIMIT['db_cap'] - stats['primary'] + path.stat().st_size) // db.execute(
                'PRAGMA page_size').fetchone()[0]
            db.execute(f'PRAGMA max_page_count={pages}')
        log = Journal(db, path)
        require(digest(log.meta('manifest')) == digest(manifest), 'shard manifest mismatch')
        require(expected is None or log.head == expected, 'unexpected journal head')
        yield log
    finally:
        db.close()


def append(log, key, meta, payload):
    capacity(log.path.parent, len(payload)+len(json.dumps(meta)))
    log.add(key, meta, payload)


def check_chain(path, expected):
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    try:
        log = Journal(db, path)
        require(log.head == expected, 'backup head mismatch')
        return log.meta('manifest')
    finally:
        db.close()


def verified_parts(directory, expected):
    m = read_json(directory/'backup.json')
    require(digest(m) == expected and len(m['parts']) > 0, 'unexpected backup manifest')
    h = hashlib.sha256()
    for i, (n, sha) in enumerate(m['parts']):
        data = (directory/f'part-{i:04}.bin').read_bytes()
        require(0 < n == len(data) <= LIMIT['part_bytes'] and
                hashlib.sha256(data).hexdigest() == sha, 'damaged or out-of-order part')
        h.update(data)
    require(h.hexdigest() == m['sha256'], 'reassembly checksum mismatch')
    return m


def backup(root, block, head):
    """Run under the campaign lock with the writer closed. Resume interrupted part copies."""
    src = database(root, block)
    binding = check_chain(src, head)
    require(not any(Path(str(src)+s).exists() for s in ('-wal', '-journal')), 'unclosed database')
    out = src.parent/f'backup-{block}'
    out.mkdir(mode=0o700, exist_ok=True)
    parts = []
    with src.open('rb') as f:
        while chunk := f.read(LIMIT['part_bytes']):
            target = out/f'part-{len(parts):04}.bin'
            h = hashlib.sha256(chunk).hexdigest()
            if not target.exists():
                capacity(src.parent)
                publish(target, [chunk])
            require(file_sha(target) == h, 'existing backup part mismatch')
            parts.append([len(chunk), h])
    m = dict(head=head, sha256=file_sha(src), parts=parts, binding=digest(binding), block=block)
    if not (out/'backup.json').exists():
        put_json(out/'backup.json', m)
    verified_parts(out, digest(m))
    return digest(m)


def restore(directory, expected, destination):
    """Restore into a new file only. Never trust a digest supplied by the backup itself."""
    m = verified_parts(directory, expected)
    target = database(destination, m['block'])
    need = sum(n for n, _ in m['parts']) + LIMIT['reserve'] + 16*MIB
    if shutil.disk_usage(target.parent).free < need:
        raise OSError(28, 'insufficient restoration space')
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder)/'restored'
        publish(tmp, ((directory/f'part-{i:04}.bin').read_bytes() for i in range(len(m['parts']))))
        require(file_sha(tmp) == m['sha256'] and
                digest(check_chain(tmp, m['head'])) == m['binding'], 'invalid restored journal')
        os.link(tmp, target)
        sync_dir(target.parent)
    return m['head']
