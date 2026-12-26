"""Resumable shared prefix, four training rounds, and immutable per-run receipts."""
from dataclasses import dataclass
from time import perf_counter

from bc.artifacts import digest
from bc.data import TEACHER
from v2.care_task import CareControl
from v2.evaluation import state_hash

from .design import ARCHS, DATASET, INTERVALS, METHODS, Rows
from .learning import Curves, Learner, fingerprint
from .rollouts import (Panel, admit, collect_panel, composition, novelty, selected_rows)
from .storage import pack, unpack


def checkpoint_key(arch, seed, method, interval):
    arm = 'shared' if interval <= INTERVALS else method
    return f'fit/{arch}/{seed}/{arm}/{interval:02}'


def train_keys(arch, seed, method, r):
    arm = 'expert' if method == 'matched' else f'{arch}/{seed}/dagger'
    return (f'rollout/{arm}/{r}', f'admission/{arm}/{r}')


def cost(panel, expert):
    decisions = len(panel.arrays['action'])
    # A parent may die before maturation. Exclude ticks with no adult decision.
    batches = sum(len(set(panel.arrays['tick'][sl])) for sl in panel.slices())
    return dict(families=len(panel.worlds), simulated_ticks=sum(w['elapsed_ticks'] for w in panel.worlds),
                absorbing_ticks=sum(w['absorbing_ticks'] for w in panel.worlds),
                expert_controlled=decisions if expert else 0, student_controlled=0 if expert else decisions,
                expert_forward_calls=batches if expert else 0, expert_rows=decisions if expert else 0)


@dataclass
class Aggregate:
    rows: Rows
    identity: str
    rounds: list


class Campaign:
    def __init__(self, log, plan, original, heldout):
        self.log, self.plan = log, plan
        self.identity = log.meta('manifest')['dataset']
        if not plan.fixture and self.identity != DATASET:
            raise ValueError('wrong base dataset')
        if len(original.y) != plan.size or log.meta('manifest')['allocation']['fixture'] != plan.fixture:
            raise ValueError('fixture and study data cannot be mixed')
        self.original, self.heldout = original, heldout
        self.curves = Curves(original, heldout)

    def base(self):
        return Aggregate(self.original, self.identity, [])

    def check_run(self, arch, seed, method):
        if arch not in ARCHS or type(seed) is not int or seed not in self.plan.seeds or method not in METHODS:
            raise ValueError('unknown architecture, seed or method')

    def raw_panel(self, arch, seed, method, r, policy=None):
        self.check_run(arch, seed, method)
        self.plan.block(r)
        if method == 'fixed':
            raise ValueError('no fixed BC rollout')
        raw, _ = train_keys(arch, seed, method, r)
        expert = method == 'matched'
        origin = TEACHER if expert else checkpoint_key(arch, seed, method, r*INTERVALS)
        policy_hash = state_hash(CareControl(TEACHER)) if expert else self.log.meta(origin)['states']['weights']
        binding = dict(round=r, controller=origin, policy=policy_hash, method=method)
        if raw not in self.log.index:
            if policy is None:
                raise ValueError(f'missing rollout {raw}')
            if state_hash(policy) != policy_hash:
                raise ValueError('wrong frozen rollout weights')
            start = perf_counter()
            panel = collect_panel(self.plan, r, policy, 'sampled' if expert else 'greedy')
            payload = panel.encode()
            self.log.add(raw, dict(**binding, **cost(panel, expert), seconds=perf_counter()-start), payload)
        if any(self.log.meta(raw)[k] != v for k,v in binding.items()):
            raise ValueError('rollout origin mismatch')
        panel = Panel.decode(self.log.read(raw)).check(self.plan, r)
        if any(self.log.meta(raw)[k] != v for k,v in cost(panel, expert).items()):
            raise ValueError('incorrect interaction accounting')
        return panel

    def extend(self, arch, seed, method, r, previous, learner=None):
        """Rebuild from immutable deltas. Reopening never calls the teacher for saved labels."""
        self.check_run(arch, seed, method)
        if method == 'fixed' or r != len(previous.rounds)+1:
            raise ValueError('invalid aggregate append')
        # Prevent a caller from mixing deltas from different policies or seeds.
        for j, delta in enumerate(previous.rounds, 1):
            previous_raw, previous_labels = train_keys(arch, seed, method, j)
            if (delta['raw'] != previous_raw or delta['admission'] != previous_labels
                    or delta['link'] != self.log.link(previous_labels)):
                raise ValueError('foreign round history')
        parent = previous.rounds[-1]['aggregate'] if previous.rounds else self.identity
        if previous.identity != parent or len(previous.rows.y) != self.plan.size+(r-1)*self.plan.increment:
            raise ValueError('incorrect aggregate parent')
        expert = method == 'matched'
        raw, labels = train_keys(arch, seed, method, r)
        policy = None if learner is None else (CareControl(TEACHER) if expert else learner.policy)
        panel = self.raw_panel(arch, seed, method, r, policy)
        if not expert:
            # Even if this is the first requested arm, finish student collection first.
            reference = self.raw_panel(arch, seed, 'matched', r,
                                       None if learner is None else CareControl(TEACHER))
            panel.check(self.plan, r, reference)
        origin = dict(rollout=self.log.link(raw), method=method, round=r, parent=previous.identity,
                      label_source='steering' if expert else 'observation_only_offline')
        if labels not in self.log.index:
            if learner is None:
                raise ValueError('missing admission receipt')
            start = perf_counter()
            sample = admit(self.plan, r, panel, method)
            rows = selected_rows(self.plan, r, panel, method, sample)
            payload = pack(sample, composition=composition(panel, sample['index']),
                           novelty=novelty(previous.rows, rows, panel, sample))
            self.log.add(labels, dict(**origin, admitted=len(rows.y), expert_forward_calls=int(not expert),
                                      expert_rows=0 if expert else len(rows.y),
                                      seconds=perf_counter()-start), payload)
        if any(self.log.meta(labels)[k] != v for k,v in origin.items()):
            raise ValueError('foreign aggregate or label source')
        receipt = self.log.meta(labels)
        if (receipt['admitted'] != self.plan.increment or receipt['expert_forward_calls'] != int(not expert)
                or receipt['expert_rows'] != (0 if expert else self.plan.increment)):
            raise ValueError('incorrect expert query accounting')
        sample, _ = unpack(self.log.read(labels))
        rows = selected_rows(self.plan, r, panel, method, sample)
        combined = previous.rows.append(rows)
        new_id = digest([previous.identity, method, r, self.log.meta(raw)['policy'],
                         fingerprint((sample['index'].tobytes(), rows.x, rows.y)),
                         [w['initial_hash'] for w in panel.worlds]])
        return Aggregate(combined, new_id, previous.rounds + [dict(
            raw=raw, admission=labels, link=self.log.link(labels), aggregate=new_id)])

    def read_checkpoint(self, arch, seed, method, interval, data):
        key = checkpoint_key(arch, seed, method, interval)
        meta = self.log.meta(key)
        if data.rounds != meta['rounds'] or data.identity != meta['aggregate']:
            raise ValueError('checkpoint and cumulative training data differ')
        learner = Learner.load(self.log.read(key), (arch, seed), self.identity, data.identity,
                               interval, meta['states'])
        if meta['budget'] != learner.check(self.plan, method, interval, len(data.rows.y)):
            raise ValueError('budget mismatch')
        return learner

    def fit(self, arch, seed, method):
        self.check_run(arch, seed, method)
        if any(key.startswith('diagnostic/') for key in self.log.index):
            raise ValueError('training closed when diagnostics began')
        data, learner = self.base(), Learner(arch, seed, self.identity)
        initial = learner.hashes()
        previous = self.log.link('manifest')
        fork = None
        for i in range(41):
            if method != 'fixed' and i in (9, 17, 25, 33):
                data = self.extend(arch, seed, method, (i-1)//INTERVALS, data, learner)
            key = checkpoint_key(arch, seed, method, i)
            binding = dict(previous=previous, initial=initial, fork=fork)
            if key in self.log.index:
                if any(self.log.meta(key)[k] != v for k,v in binding.items()):
                    raise ValueError('wrong prefix or checkpoint link')
                learner = self.read_checkpoint(arch, seed, method, i, data)
            else:
                start = perf_counter()
                if i:
                    learner.advance(self.plan, method, data.rows)
                budget = learner.check(self.plan, method, i, len(data.rows.y))
                scores = self.curves.measure(learner.policy, data.rows)
                blob = learner.save(data.identity)
                self.log.add(key, dict(**binding, interval=i, states=learner.hashes(), budget=budget,
                                       aggregate=data.identity, rounds=data.rounds, scores=scores,
                                       seconds=perf_counter()-start), blob)
            previous = self.log.link(key)
            if i == INTERVALS:
                # All three arms load the same serialized Adam state, weights and RNG.
                before = learner.hashes()
                learner = self.read_checkpoint(arch, seed, method, i, data)
                if learner.hashes() != before:
                    raise ValueError('fork failed exact restoration')
                fork = dict(link=previous, states=before)
        return self.ledger(arch, seed, method)

    def ledger(self, arch, seed, method):
        self.check_run(arch, seed, method)
        keys = [checkpoint_key(arch, seed, method, i) for i in range(41)]
        budget = self.plan.budget(method, 40)
        if self.log.meta(keys[-1])['budget'] != budget:
            raise ValueError('incomplete budget')
        for r in range(1, budget['rounds']+1):
            keys.extend(train_keys(arch, seed, method, r))
        costs = {field: sum(self.log.meta(k).get(field, 0) for k in keys)
                 for field in ('expert_controlled', 'student_controlled', 'expert_rows',
                               'expert_forward_calls', 'simulated_ticks', 'absorbing_ticks',
                               'families', 'admitted', 'seconds')}
        if costs['admitted'] != budget['additional_labels']:
            raise ValueError('admissions budget mismatch')
        return dict(architecture=arch, seed=seed, method=method, **budget, incremental_cost=costs,
                    endpoint=self.log.link(checkpoint_key(arch, seed, method, 40)))

    def ready(self):
        return [self.ledger(a, s, m) for a,s in self.plan.pairs() for m in METHODS]
