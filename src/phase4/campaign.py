"""Admission, uninterrupted and resumable execution share the same closed ledger."""
import time

from bc.artifacts import digest
from dagger.storage import unpack
from v2.care_task import CONDITIONS
from .frozen import endpoint
from .journal import (append, backup, capacity, database, external, file_sha, lock, open_shard,
                      put_json, read_json, verified_parts)
from .layouts import admit, native, registry_summary
from .plan import (NEURAL, SLOTS, Panel, config, plan_id, require, schedule)
from .rollout import raw_panel, validate_raw
from .scoring import score, check_score


def screen(root, prior, endpoints):
    root = external(root)
    root.mkdir(mode=0o700)
    capacity(root)
    ledger = []
    try:
        reg = admit(prior, fixture=False, ledger=ledger)
    except Exception:
        put_json(root/'rejected.json', ledger)
        raise
    binding = dict(plan=plan_id(), endpoints=endpoints, registry=reg)
    put_json(root/'admission.json', binding)
    return dict(admission=digest(binding), diversity=reg['diversity'])


def reviewed(root, approval, prior, endpoints):
    doc = read_json(external(root)/'admission.json')
    require(digest(doc) == approval and doc['plan'] == plan_id()
            and digest(doc['endpoints']) == digest(endpoints), 'unreviewed schedule or input drift')
    reg = doc['registry']
    # The approved digest binds the replay-verified ledger. Reopening a report,
    # status or backup must never start a second candidate screen.
    require(reg['diversity'] == registry_summary(reg, prior, fixture=False), 'diversity drift')
    return doc


def manifest(doc, block):
    schedule(block)
    return dict(schema=config()['schema'], block=block, admission=digest(doc),
                fixture=doc['registry']['fixture'], plan=doc['plan'])


def energies(panel):
    return [4 if panel.arm == 'C1' else CONDITIONS[j].parent_energy for _, j in panel.pairs]


def starts(panel, reg):
    result = []
    for number, i in panel.pairs:
        b = reg['bases'][number]
        s = native(b['seed'], i, fixture=reg['fixture'])
        require(s.stratum == SLOTS[number].stratum and
                s.identity() == b['families'][f'A/{i}'], 'native pairing failure')
        view = s if panel.arm == 'A' else s.view(panel.arm)
        require(view.identity() == b['families'][f'{panel.arm}/{i}'], 'transformed pairing failure')
        result.append(view)
    return result


def raw_key(panel):
    return 'raw/'+panel.key


def teacher_key(panel):
    return raw_key(Panel(panel.block, panel.arm, 'teacher'))


def score_key(panel):
    return 'offline/'+panel.key


def origin(doc, panel):
    # Independent of controller, including ordered condition, full initial and action seed.
    return digest([(s, i, b['seed'], b['families'][f'{panel.arm}/{i}']['full'])
                   for s, i in panel.pairs for b in [doc['registry']['bases'][s]]])


def endpoint_id(ep):
    return dict(receipt=ep.receipt, weights=ep.weights, aggregate=ep.aggregate)


def read_panel(log, p):
    r = validate_raw(log.read(raw_key(p)), energies(p), p.controller in NEURAL)
    teacher = p.controller == 'teacher'
    ref = r if teacher else unpack(log.read(teacher_key(p)))[0]
    scores, info = check_score(log.read(score_key(p)), r, ref, p.controller in NEURAL, teacher)
    return r, ref, scores, info


def reconcile(log, doc, panels, *, complete, deep=False):
    """Reject gaps, wrong links, extra keys, foreign panels and partial publication."""
    order = ['manifest'] + [key for p in panels for key in (raw_key(p), score_key(p))]
    keys = list(log.index)
    require(keys == order[:len(keys)] and (not complete or len(keys) == len(order)),
            'missing, duplicate or out-of-order panels')
    for p in panels:
        raw, scored = raw_key(p), score_key(p)
        if raw not in log.index:
            break
        hd = log.meta(raw)
        ep = (doc['endpoints'][p.controller] if p.controller in NEURAL else
              endpoint_id(endpoint(None, p.controller)))
        require(hd['initial'] == origin(doc, p) and hd['n'] == len(p.pairs) and
                hd['controller'] == {k: ep[k] for k in ('weights', 'receipt', 'aggregate')},
                'wrong start or endpoint')
        if scored in log.index:
            h = log.meta(scored)
            require(h['source'] == log.link(raw) and h['reference'] == log.link(teacher_key(p)),
                    'mispaired offline scores')
            if deep:
                read_panel(log, p)
    return dict(head=log.head, raw=len(keys)//2, scored=(len(keys)-1)//2, planned=len(panels),
                next_key=order[len(keys)] if len(keys) < len(order) else None)


def execute(log, doc, panels, load, *, collect=raw_panel, build=starts):
    """Only the internal test harness supplies alternatives to the production adapters."""
    reconcile(log, doc, panels, complete=False)
    for p in panels:
        key, sk = raw_key(p), score_key(p)
        if sk in log.index:
            continue
        ep = load(p.controller)
        neural = p.controller in NEURAL
        if neural:
            require(all(doc['endpoints'][p.controller][k] == v for k, v in endpoint_id(ep).items()),
                    'foreign model')
        if key not in log.index:
            capacity(log.path.parent)
            t0, cpu = time.monotonic(), time.process_time()
            body = collect(build(p, doc['registry']), ep, neural=neural)
            raw = validate_raw(body, energies(p), neural)
            append(log, key, dict(initial=origin(doc, p), n=len(p.pairs),
                                  controller=endpoint_id(ep), seconds=time.monotonic()-t0,
                                  cpu=time.process_time()-cpu), body)
        else:
            raw = validate_raw(log.read(key), energies(p), neural)
        # A committed raw panel is sufficient to recover after interruption here.
        t0, cpu = time.monotonic(), time.process_time()
        teacher = p.controller == 'teacher'
        ref = raw if teacher else unpack(log.read(teacher_key(p)))[0]
        body = score(raw, ref, ep, neural=neural, anchor=p.arm == 'A' and p.block < 4)
        check_score(body, raw, ref, neural, teacher)
        append(log, sk, dict(source=log.link(key), reference=log.link(teacher_key(p)),
                             seconds=time.monotonic()-t0, cpu=time.process_time()-cpu), body)
    return reconcile(log, doc, panels, complete=True)


def verify_copy(root, doc, block, certificate):
    path = database(root, block)
    cert = verified_parts(path.parent/f'backup-{block}', certificate)
    require(cert['block'] == block and cert['binding'] == digest(manifest(doc, block))
            and cert['sha256'] == file_sha(path), 'wrong verified block')
    with open_shard(path, manifest(doc, block), expected=cert['head']) as journal:
        return reconcile(journal, doc, schedule(block), complete=True)


def run_block(root, doc, block, train, expected, previous):
    panels = schedule(block)
    require(doc['registry']['fixture'] is False and len(previous) == block, 'missing custody record')
    with lock(root):
        for j, prior in enumerate(previous):
            verify_copy(root, doc, j, prior)
        path = database(root, block)
        if not path.exists():
            require(not (path.parent/f'backup-{block}').exists() and
                    not any(database(root, j).exists() for j in range(block+1, 8)),
                    'prior shard evidence exists, restore the missing block before continuing')
        with open_shard(path, manifest(doc, block), write=True, expected=expected) as log:
            result = execute(log, doc, panels, lambda name: endpoint(train, name))
        result['backup'] = backup(root, block, result['head'])
    return result
