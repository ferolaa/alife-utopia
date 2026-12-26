"""Read-only integrity and completeness checks. No simulation, training or label queries."""
from .campaign import checkpoint_key, train_keys
from .design import METHODS
from .diagnostics import EXPERT, UNIFORM, evaluation_keys
from .rollouts import Panel
from .storage import unpack


def expected(plan):
    fit, panels = set(), {EXPERT, UNIFORM}
    for arch, seed in plan.pairs():
        for method in METHODS:
            fit.update(checkpoint_key(arch, seed, method, i) for i in range(41))
            if method != 'fixed':
                for r in range(1, 5):
                    fit.update(train_keys(arch, seed, method, r))
    panels.update(key for key,_ in evaluation_keys(plan))
    return fit, panels


def accounting(log):
    """Physical work committed once, irrespective of the number of logical consumers."""
    fields = ('expert_controlled', 'student_controlled', 'uniform_controlled', 'expert_rows',
              'expert_forward_calls', 'simulated_ticks', 'absorbing_ticks', 'admitted', 'seconds')
    result = {}
    for prefix in ('fit', 'rollout', 'admission', 'diagnostic'):
        entries = [log.meta(k) for k in log.index if k.startswith(prefix+'/')]
        result[prefix] = {field: sum(x.get(field, 0) for x in entries) for field in fields}
        result[prefix]['events'] = len(entries)
    result['expert_forward_calls'] = sum(x['expert_forward_calls'] for x in result.values())
    result['expert_rows'] = sum(result[k]['expert_rows'] for k in ('rollout','admission','diagnostic'))
    result['seconds'] = sum(result[k]['seconds'] for k in ('fit','rollout','admission','diagnostic'))
    steps = [log.meta(k) for k in log.index if k.startswith('fit/') and log.meta(k)['interval']]
    result.update(physical_updates=len(steps)*len(log.meta('manifest')['batches']),
                  physical_presentations=len(steps)*sum(log.meta('manifest')['batches']))
    starts = [k[:-6] for k in log.index if k.startswith('invocation/') and k.endswith('/start')]
    result['incomplete_commands'] = [k for k in starts if k+'/finish' not in log.index]
    result['completed_command_seconds'] = sum(log.meta(k+'/finish')['wall_seconds'] for k in starts
                                              if k+'/finish' in log.index)
    return result


def verify_training(campaign):
    log, plan = campaign.log, campaign.plan
    for a, s in plan.pairs():
        baseline = None
        for method in METHODS:
            data, prev = campaign.base(), log.link('manifest')
            for i in range(41):
                if method != 'fixed' and i in (9,17,25,33):
                    data = campaign.extend(a, s, method, (i-1)//8, data)
                key = checkpoint_key(a, s, method, i)
                meta = log.meta(key)
                if meta['previous'] != prev or meta['interval'] != i:
                    raise ValueError('checkpoint dependency mismatch')
                if i == 0:
                    baseline = meta['states']
                if meta['initial'] != baseline:
                    raise ValueError('initialization mismatch')
                if i > 8:
                    fork = checkpoint_key(a, s, method, 8)
                    if meta['fork'] != dict(link=log.link(fork), states=log.meta(fork)['states']):
                        raise ValueError('fork mismatch')
                campaign.read_checkpoint(a, s, method, i, data)
                if method == 'dagger' and i > 8:
                    matched = log.meta(checkpoint_key(a, s, 'matched', i))
                    if any(meta['states'][k] != matched['states'][k] for k in ('shuffle','order')):
                        raise ValueError('unmatched order')
                prev = log.link(key)


def verify_panels(campaign):
    log, plan = campaign.log, campaign.plan
    ref = Panel.decode(log.read(EXPERT)).check(plan, 'diagnostic')
    for key, run in [(EXPERT, None), (UNIFORM, None), *evaluation_keys(plan)]:
        if key not in log.index:
            continue
        arrays, info = unpack(log.read(key))
        panel = Panel(info['worlds'], arrays).check(plan, 'diagnostic', ref)
        meta = log.meta(key)
        if key != EXPERT and meta['reference'] != log.link(EXPERT):
            raise ValueError('diagnostic reference mismatch')
        if run:
            a, s, m, i, mode = run
            source = checkpoint_key(a, s, m, i)
            if (meta['origin'] != log.link(source) or meta['mode'] != mode
                    or meta['controller'] != log.meta(source)['states']['weights']
                    or meta['aggregate'] != log.meta(source)['aggregate']
                    or arrays['on_teacher_logits'].shape != (len(ref.arrays['action']), 6)
                    or arrays['offline_labels'].shape != arrays['action'].shape):
                raise ValueError('incorrect evaluation provenance')
        report = info['report']
        families = report['families']
        for w, row in zip(panel.worlds, families, strict=True):
            if any(row[k] != w[k] for k in ('world_seed', 'initial_hash', 'condition')):
                raise ValueError('mismatched trial identity')
            if row['joint_survival'] != (w['independent'] and w['parent_alive'] and w['pup_alive']):
                raise ValueError('incorrect joint survival')
        if (len(families) != report['summary']['trials']
                or sum(int(w['joint_survival']) for w in families) != report['summary']['joint_survival']):
            raise ValueError('incorrect diagnostic denominator')
        refs = {'original_training': plan.size, 'model_training': plan.size}
        if run:
            refs['model_training'] = plan.budget(m, i)['aggregate_rows']
        for name, count in refs.items():
            for role in ('student_states', 'teacher_states'):
                if report['diagnostics'][name][role]['overlap']['reference_rows'] != count:
                    raise ValueError('incorrect novelty reference')


def verify(campaign, require='partial'):
    """Opening the journal already verified every checksum, including in partial runs."""
    log, plan = campaign.log, campaign.plan
    fit, panels = expected(plan)
    keys = {k for k in log.index if not k.startswith('invocation/')}
    if keys - fit - panels - {'manifest'}:
        raise ValueError('unexpected record')
    complete = fit <= keys
    if not complete and (require != 'partial' or keys & panels):
        raise ValueError('training incomplete')
    if require == 'diagnostic' and not panels <= keys:
        raise ValueError('diagnostics incomplete')
    if complete:
        verify_training(campaign)
    if keys & panels:
        verify_panels(campaign)
    return dict(head=log.head, bytes=log.path.stat().st_size, records=len(keys),
                training_missing=len(fit-keys), diagnostics_missing=len(panels-keys),
                committed_cost=accounting(log), endpoints=campaign.ready() if complete else [])
