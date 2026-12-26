"""Whole-world teacher demonstrations, with lossless policy inputs and row identities."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch

from brain import ACTIONS, SENSES
from v2.care_task import CONDITIONS, CareControl, CareTask, checked_seed
from .artifacts import check_provenance, digest, new_output, provenance, sha256, write_json
from .metrics import overlap

SEEDS = {
    'train': tuple(range(9_002_000, 9_002_016)),
    'heldout': tuple(range(9_004_000, 9_004_006)),
    'diagnostic': tuple(range(9_006_000, 9_006_008)),
}
DEMO_SPLITS = ('train', 'heldout')
TEACHER = 'forage_care'
OUTCOME_FIELDS = ('independent', 'parent_alive_at_independence', 'posthumous_independence',
                  'parent_alive', 'pup_alive', 'care_ticks', 'attended_ticks',
                  'parent_feeds', 'pup_feeds', 'parent_at_risk_ticks', 'pup_at_risk_ticks',
                  'parent_adult_decisions', 'pup_adult_decisions', 'adult_decisions',
                  'parent_death_tick', 'pup_death_tick', 'independence_tick',
                  'outcome_followup_ticks', 'absorbing_ticks')


def panel(split):
    """Check the entire allocation before the first world is constructed."""
    seeds = [s for block in SEEDS.values() for s in block]
    if (set(SEEDS) != {*DEMO_SPLITS, 'diagnostic'} or not all(SEEDS.values())
            or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError('invalid or overlapping world seed blocks')
    for seed in seeds:
        checked_seed(seed, 'technical')
    if split not in SEEDS or not CONDITIONS or len(set(CONDITIONS)) != len(CONDITIONS):
        raise ValueError('unknown split or invalid conditions')
    return [(s, c) for s in SEEDS[split] for c in CONDITIONS]


def rollout(task, policy, seed, condition):
    episode = task.collect(policy, seed, condition, split='technical')
    if (episode.truncated or episode.horizon != 100 or
            episode.metrics['outcome_followup_ticks'] != 100):
        raise RuntimeError('incomplete supplied-family follow-up')
    return episode


def observations(transitions):
    # v2 stores raw senses as doubles, but passes float32 to the actor.
    return torch.tensor([t.observation for t in transitions], dtype=torch.float32)


@dataclass
class Demonstrations:
    x: torch.Tensor
    y: torch.Tensor
    world: torch.Tensor
    agent: torch.Tensor
    tick: torch.Tensor
    worlds: list[dict]

    def validate(self, split):
        expected = panel(split)
        n = len(self.y)
        if (not n or self.x.shape != (n, 12) or self.x.dtype != torch.float32
                or not torch.isfinite(self.x).all() or len(self.worlds) != len(expected)
                or any(a.dtype != torch.long or a.shape != (n,)
                       for a in (self.y, self.world, self.tick, self.agent))):
            raise ValueError('invalid demonstration shapes, types or observations')
        start = 0
        for i, ((seed, condition), row) in enumerate(zip(expected, self.worlds)):
            stop = start + row['decisions']
            if (row['world_seed'] != seed or row['action_seed'] != seed
                    or row['condition'] != asdict(condition) or not start < stop <= n
                    or not (self.world[start:stop] == i).all()):
                raise ValueError('wrong world, split or row count')
            # Each actor acts every tick from its first adult action through death.
            ids = self.agent[start:stop]
            ticks = self.tick[start:stop]
            order = 2 * ticks + ids
            if (ids[0] != 0 or not ((ids == 0) | (ids == 1)).all()
                    or not (order[1:] > order[:-1]).all() or ticks[-1] >= 100):
                raise ValueError('invalid actor/tick order')
            for actor, first in ((0, 0), (1, 59)):
                actual = ticks[ids == actor]
                if not torch.equal(actual, torch.arange(first, first + len(actual))):
                    raise ValueError('invalid adult decision clock')
            start = stop
        if start != n or not torch.equal(CareControl(TEACHER)(self.x).argmax(1), self.y):
            raise ValueError('unaccounted decisions or inconsistent teacher labels')


def collect(split):
    if split not in DEMO_SPLITS:
        raise ValueError('only demonstration blocks can supply labels')
    task, teacher = CareTask(), CareControl(TEACHER).eval()
    worlds, records, indices = [], [], []
    for i, (seed, condition) in enumerate(panel(split)):
        episode = rollout(task, teacher, seed, condition)
        # Retain outcomes from the demonstration itself. No extra evaluation worlds.
        outcome = {key: episode.metrics[key] for key in OUTCOME_FIELDS}
        worlds.append(dict(world_seed=seed, action_seed=episode.action_seed,
                           condition=asdict(condition), initial_hash=episode.initial_hash,
                           initial_conditions=episode.metrics['initial_conditions'],
                           decisions=episode.decisions, outcome=outcome))
        records.extend(episode.transitions)
        indices.extend([i] * episode.decisions)
    result = Demonstrations(observations(records), torch.tensor([t.action for t in records]),
                            torch.tensor(indices), torch.tensor([t.agent for t in records]),
                            torch.tensor([t.tick for t in records]), worlds)
    result.validate(split)
    return result


def frequencies(actions):
    return dict(zip(ACTIONS, torch.bincount(actions, minlength=len(ACTIONS)).tolist()))


def collect_dataset(output):
    output = new_output(output)
    metadata = dict(provenance=provenance(), teacher=TEACHER, actions=list(ACTIONS),
                    generation=dict(seeds={s: list(SEEDS[s]) for s in DEMO_SPLITS},
                                    conditions=[asdict(c) for c in CONDITIONS], horizon=100,
                                    order='seed, condition, tick, agent', observation_dtype='float32',
                                    action_seed='world_seed', retain_all_adult_decisions=True),
                    senses=list(SENSES), agents=['parent', 'pup'], splits={})
    inputs = {}
    for split in DEMO_SPLITS:
        data = collect(split)
        inputs[split] = data.x
        path = output / f'{split}.npz'
        with path.open('xb') as stream:
            np.savez(stream, x=data.x.numpy(), y=data.y.numpy(), world=data.world.numpy(),
                     agent=data.agent.numpy(), tick=data.tick.numpy())
        metadata['splits'][split] = dict(sha256=sha256(path), worlds=data.worlds,
                                         examples=len(data.y), classes=frequencies(data.y))
    metadata['heldout_overlap'] = overlap(inputs['train'], inputs['heldout'])[1]
    check_provenance(metadata['provenance'])
    metadata['dataset_sha256'] = digest(metadata)
    write_json(output/'dataset.json', metadata)
    return metadata['dataset_sha256']


def verify_dataset(directory, expected_sha256=None):
    """Validate the full artifact identity without decoding any demonstration rows."""
    directory = Path(directory)
    meta = json.loads((directory/'dataset.json').read_text())
    identity = meta.pop('dataset_sha256')
    if (digest(meta) != identity or meta['teacher'] != TEACHER
            or meta['senses'] != list(SENSES) or meta['actions'] != list(ACTIONS)
            or set(meta['splits']) != set(DEMO_SPLITS)):
        raise ValueError('dataset metadata mismatch')
    if expected_sha256 is not None and identity != expected_sha256:
        raise ValueError('dataset does not match the deployment checkpoint')
    check_provenance(meta['provenance'])
    for split in DEMO_SPLITS:
        if sha256(directory / f'{split}.npz') != meta['splits'][split]['sha256']:
            raise ValueError('dataset checksum mismatch')
    return identity, meta


def training_observations(directory, expected_sha256):
    """Offline coverage reference. Never decode labels or held-out observations."""
    _, meta = verify_dataset(directory, expected_sha256)
    with np.load(Path(directory)/'train.npz', allow_pickle=False) as archive:
        x = torch.from_numpy(archive['x'])
    if x.shape != (meta['splits']['train']['examples'], 12) or x.dtype != torch.float32:
        raise ValueError('invalid coverage reference')
    return x


def load_dataset(directory):
    directory = Path(directory)
    identity, meta = verify_dataset(directory)
    splits = {}
    for split in DEMO_SPLITS:
        info = meta['splits'][split]
        path = directory / f'{split}.npz'
        with np.load(path, allow_pickle=False) as archive:
            data = Demonstrations(**{k: torch.from_numpy(v) for k, v in archive.items()},
                                  worlds=info['worlds'])
        data.validate(split)
        if len(data.y) != info['examples'] or frequencies(data.y) != info['classes']:
            raise ValueError('incorrect demonstration summary')
        splits[split] = data
    if overlap(splits['train'].x, splits['heldout'].x)[1] != meta['heldout_overlap']:
        raise ValueError('incorrect demonstration overlap')
    return identity, splits
