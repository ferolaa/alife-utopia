from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]

from phase4.plan import FIXTURES
from v2.care_task import CareTask


@pytest.fixture(autouse=True)
def technical_only(monkeypatch):
    initialize = CareTask.initialize

    def guard(self, seed, condition, split):
        assert type(seed) is int and seed in FIXTURES and split == 'technical'
        return initialize(self, seed, condition, split)
    monkeypatch.setattr(CareTask, 'initialize', guard)
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)

import sqlite3
from types import SimpleNamespace

from bc.artifacts import digest
from dagger.storage import pack
from phase4 import campaign, journal
from phase4.frozen import Endpoint, endpoint, historical
from phase4.plan import Panel, NEURAL, indices
from phase4.rollout import CARE
from phase4.journal import (open_shard, append, database, restore, backup, capacity,
                            lock, file_sha, verified_parts, LIMIT)
from v2.evaluation import state_hash
from v2.models import Policy


def test_space_margin_lock_and_foreign_path(tmp_path,monkeypatch):
    with lock(tmp_path), pytest.raises(BlockingIOError):
        with lock(tmp_path):
            pytest.fail('two writers')
    with pytest.raises(ValueError):
        database(ROOT,0)
    need = 2*LIMIT['db_cap']+LIMIT['temporary']+LIMIT['reserve']
    monkeypatch.setattr(journal.shutil,'disk_usage',lambda p:SimpleNamespace(free=need))
    assert capacity(tmp_path)['required']==need
    with pytest.raises(OSError):
        capacity(tmp_path,LIMIT['db_cap'])
    monkeypatch.setattr(journal.shutil,'disk_usage',lambda p:SimpleNamespace(free=need-1))
    with pytest.raises(OSError):
        with open_shard(database(tmp_path,0),{},write=True,expected='new'):
            pytest.fail('low space admitted')
    assert not database(tmp_path,0).exists()


def test_atomic_duplicate_and_torn_write(tmp_path):
    p=database(tmp_path,0)
    with open_shard(p,{'id':1},write=True,expected='new') as log:
        append(log,'a',{'events':1},b'body')
        h=log.head
        with pytest.raises(ValueError):
            append(log,'a',{},b'repeat')
        with pytest.raises(InterruptedError):
            with log.db:
                log.db.execute("insert into evidence values(3,'torn','{}',x'01','bad')")
                raise InterruptedError
    with open_shard(p,{'id':1},write=True,expected=h) as log:
        assert list(log.index)==['manifest','a'] and log.head==h
    for m,head in [({'id':2},h),({'id':1},'new'),({'id':1},'bad')]:
        with pytest.raises(ValueError):
            with open_shard(p,m,write=True,expected=head):
                pytest.fail('unexpected resume')
    with sqlite3.connect(p) as conn:
        conn.execute("update evidence set body=x'00' where name='a'")
    conn.close()
    with pytest.raises(ValueError, match='chain'):
        with open_shard(p,{'id':1}):
            pytest.fail('damaged body accepted')
    with pytest.raises(ValueError, match='wrong historical'):
        with historical(p,'training'):
            pytest.fail('foreign training accepted')


def test_split_backup_restart_integrity_and_restore(tmp_path,monkeypatch):
    monkeypatch.setitem(LIMIT,'part_bytes', 8192)
    p=database(tmp_path,1)
    with open_shard(p,{'id':2},write=True,expected='new') as log:
        append(log,'panel',{},b'abc'*9000)
        h=log.head
    before=file_sha(p)
    receipt=backup(tmp_path,1,h)
    assert backup(tmp_path,1,h)==receipt
    folder=tmp_path/'backup-1'
    parts=sorted(folder.glob('part-*.bin'))
    assert len(parts)>2 and all(q.stat().st_size<=8192 for q in parts)
    second=tmp_path/'second'
    second.mkdir()
    assert restore(folder,receipt,second)==h
    assert file_sha(second/p.name)==before==file_sha(p)
    with pytest.raises(FileExistsError):
        restore(folder,receipt,second)
    with pytest.raises(ValueError):
        verified_parts(folder,'stale')
    original=parts[0].read_bytes()
    parts[0].write_bytes(parts[1].read_bytes())
    with pytest.raises(ValueError):
        verified_parts(folder,receipt)
    parts[0].write_bytes(original)
    assert verified_parts(folder,receipt)['head']==h
    parts[1].unlink()
    with pytest.raises(FileNotFoundError):
        verified_parts(folder,receipt)
    assert backup(tmp_path,1,h)==receipt


def fixture_doc(ep):
    bases=[dict(seed=9000300+i, families={f'C1/{j}':dict(full=f'fixture-{i}-{j}')
                                         for j in indices('C1')}) for i in range(8)]
    return dict(plan='test',registry=dict(fixture=True,bases=bases),
                endpoints={'original/fixed/0':campaign.endpoint_id(ep)})


def synthetic_raw(seq,ep,*,neural):
    # 48 synthetic low-energy families. Parent dies at completed tick 16 and
    # the unattended pup at 26. No simulator or archived example involved.
    n=48
    x=np.zeros((n*16,12),np.float32)
    events=np.zeros((n,100),np.uint8)
    events[:,:26]=CARE
    a=dict(x=x, agent=np.zeros(n*16,np.uint8), tick=np.tile(np.arange(16,dtype=np.uint8),n),
           events=events, facts=np.tile(np.array([16,26,26,0,0],np.uint8),(n,1)),
           gains=np.zeros((n,2,2)),action=np.full(n*16,3,np.uint8))
    if neural:
        a['logits']=ep.actor(torch.from_numpy(x)).detach().numpy()
        a['action']=a['logits'].argmax(1).astype('u1')
    return pack(a)


def test_recover_between_rollout_and_scoring(tmp_path,monkeypatch):
    model=Policy()
    ep=Endpoint(model,'fixture',state_hash(model),'synthetic',.2)
    doc=fixture_doc(ep)
    panels=[Panel(0,'C1',name) for name in ('teacher','original/fixed/0')]
    m=campaign.manifest(doc,0)
    path=database(tmp_path,0)
    load=lambda n: ep if n in NEURAL else endpoint(None,n)
    calls=[]
    def build(panel,reg):
        calls.append(panel.key)
    real=campaign.score
    def fail(*args,**kwargs):
        if kwargs['neural']:
            raise InterruptedError
        return real(*args,**kwargs)
    monkeypatch.setattr(campaign,'score',fail)
    with open_shard(path,m,write=True,expected='new') as log:
        with pytest.raises(InterruptedError):
            campaign.execute(log,doc,panels,load,collect=synthetic_raw,build=build)
        head=log.head
        assert len(log.index)==4
        assert campaign.reconcile(log,doc,panels,complete=False)['next_key'].startswith('offline')
    monkeypatch.setattr(campaign,'score',real)
    with open_shard(path,m,write=True,expected=head) as log:
        info=campaign.execute(log,doc,panels,load,collect=synthetic_raw,build=build)
        assert calls==[p.key for p in panels] and info['scored']==2
        campaign.reconcile(log,doc,panels,complete=True,deep=True)
        first={k:log.read(k) for k in log.index}
        doc['registry']['bases'][0]['seed']+=1
        with pytest.raises(ValueError,match='wrong start'):
            campaign.reconcile(log,doc,panels,complete=True)
    with open_shard(database(tmp_path,1),m,write=True,expected='new') as log:
        campaign.execute(log,fixture_doc(ep),panels,load,collect=synthetic_raw,build=build)
        assert first=={k:log.read(k) for k in log.index}


def test_missing_primary_with_backup_requires_restoration(tmp_path):
    (tmp_path/'backup-0').mkdir()
    with pytest.raises(ValueError, match='restore the missing block'):
        campaign.run_block(tmp_path,{'registry':{'fixture':False}},0,None,'new',[])
    assert not database(tmp_path,0).exists()
