"""Fixed-recipe CPU behavioral cloning. No rewards or closed-loop feedback."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from v2.evaluation import state_hash
from v2.models import Policy
from .artifacts import check_provenance, frozen, new_output, provenance, sha256, write_json
from .data import load_dataset
from .metrics import conflict_targets, diagnostics, overlap

PARAMETERS = {'original': 234, 'deep': 5382}
EPOCHS = 40
BATCH_SIZE = 256
LEARNING_RATE = .003


@dataclass(frozen=True)
class Config:
    architecture: str
    seed: int
    shuffle_seed: int = 1729

    def __post_init__(self):
        if self.architecture not in PARAMETERS:
            raise ValueError('BC architecture must be original or deep')
        if any(type(s) is not int or not 0 <= s < 2**32 for s in (self.seed, self.shuffle_seed)):
            raise ValueError('invalid initialization or permutation seed')


def recipe(config):
    return dict(**asdict(config), parameters=PARAMETERS[config.architecture],
                optimizer='Adam', learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
                epochs=EPOCHS, endpoint=EPOCHS, shuffle='CPU torch.randperm each epoch, keep tail',
                loss='unweighted categorical cross-entropy, minibatch mean')


class Trainer:
    def __init__(self, config, dataset_sha256):
        self.config, self.dataset_sha256 = config, dataset_sha256
        self.policy = Policy(config.architecture, config.seed)
        if (sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
                != PARAMETERS[config.architecture] or torch.get_default_dtype() != torch.float32):
            raise RuntimeError('unexpected policy size or precision')
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LEARNING_RATE)
        self.generator = torch.Generator().manual_seed(config.shuffle_seed)
        self.epoch = self.updates = 0

    def step(self, x, y):
        if self.epoch >= EPOCHS or len(y) == 0 or len(x) != len(y):
            raise ValueError('invalid epoch or training data')
        self.policy.train()
        indices = torch.randperm(len(y), generator=self.generator)
        for batch in indices.split(BATCH_SIZE):
            self.optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.policy(x[batch]), y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite BC loss')
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in self.policy.parameters()):
                raise FloatingPointError('nonfinite BC gradient')
            self.optimizer.step()
            self.updates += 1
        self.epoch += 1

    def checkpoint(self, path):
        payload = dict(provenance=provenance(), recipe=recipe(self.config),
                       dataset_sha256=self.dataset_sha256, epoch=self.epoch, updates=self.updates,
                       shuffle_state=self.generator.get_state(), policy=self.policy.state_dict(),
                       policy_sha256=state_hash(self.policy), optimizer=self.optimizer.state_dict())
        with Path(path).open('xb') as stream:
            torch.save(payload, stream)
        return sha256(path)

    @classmethod
    def restore(cls, path, expected_sha256, dataset_sha256):
        if sha256(path) != expected_sha256:
            raise ValueError('checkpoint checksum mismatch')
        saved = torch.load(path, weights_only=True, map_location='cpu')
        check_provenance(saved['provenance'])
        spec = saved['recipe']
        config = Config(spec['architecture'], spec['seed'], spec['shuffle_seed'])
        if (spec != recipe(config) or not 0 <= saved['epoch'] <= EPOCHS
                or saved['dataset_sha256'] != dataset_sha256):
            raise ValueError('checkpoint recipe, epoch or dataset mismatch')
        trainer = cls(config, dataset_sha256)
        trainer.policy.load_state_dict(saved['policy'])
        if state_hash(trainer.policy) != saved['policy_sha256']:
            raise ValueError('policy hash mismatch')
        trainer.optimizer.load_state_dict(saved['optimizer'])
        trainer.generator.set_state(saved['shuffle_state'])
        trainer.epoch, trainer.updates = saved['epoch'], saved['updates']
        return trainer


def score(policy, data, targets, seen=None):
    with frozen(policy):
        logits = policy(data.x)
        losses = F.cross_entropy(logits, data.y, reduction='none')
        if not torch.isfinite(losses).all():
            raise FloatingPointError('nonfinite BC diagnostics')
        return diagnostics(data.y, logits.argmax(1), targets, losses=losses, seen=seen)


def plot_curves(rows, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 4), layout='constrained')
    for ax, key, label in zip(fig.subplots(1, 2), ('cross_entropy', 'accuracy'),
                              ('Cross-entropy (nats)', 'Greedy accuracy')):
        for split, group in [('train', 'all'), ('heldout', 'all'),
                             ('heldout', 'seen'), ('heldout', 'unseen')]:
            ax.plot([r['epoch'] for r in rows], [r[split][group][key] for r in rows],
                    label=split if group == 'all' else f'{split} {group}')
        ax.set(xlabel='Completed epochs', ylabel=label)
        ax.legend()
    with path.open('xb') as stream:
        fig.savefig(stream, format='png')


def train(dataset, output, config):
    output = new_output(output)
    identity, splits = load_dataset(dataset)
    train_data, heldout = splits['train'], splits['heldout']
    seen, counts = overlap(train_data.x, heldout.x)
    goals = {k: conflict_targets(d.x) for k, d in splits.items()}
    trainer = Trainer(config, identity)
    manifest = dict(provenance=provenance(), recipe=recipe(config), dataset_sha256=identity,
                    heldout_overlap=counts)
    write_json(output/'run.json', manifest)
    rows = []
    with (output/'learning.jsonl').open('x') as stream:
        for epoch in range(EPOCHS + 1):
            if epoch:
                trainer.step(train_data.x, train_data.y)
            path = output / f'epoch-{epoch:02d}.pt'
            row = dict(epoch=epoch, updates=trainer.updates, policy_sha256=state_hash(trainer.policy),
                       checkpoint_sha256=trainer.checkpoint(path),
                       train=score(trainer.policy, train_data, goals['train']),
                       heldout=score(trainer.policy, heldout, goals['heldout'], seen))
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
            rows.append(row)
    plot_curves(rows, output/'curves.png')
    check_provenance(manifest['provenance'])
    write_json(output/'complete.json', {name: sha256(output/name)
                                       for name in ('run.json', 'learning.jsonl', 'curves.png')})
    return rows[-1]['checkpoint_sha256']


def deployment_policy(directory, untrained=False):
    """Expose only the matched initialization or the prespecified final policy."""
    directory = Path(directory)
    files = json.loads((directory/'complete.json').read_text())
    if any(sha256(directory/name) != files[name] for name in ('run.json', 'learning.jsonl')):
        raise ValueError('run manifest or learning log mismatch')
    manifest = json.loads((directory/'run.json').read_text())
    check_provenance(manifest['provenance'])
    rows = [json.loads(line) for line in (directory/'learning.jsonl').read_text().splitlines()]
    if [r['epoch'] for r in rows] != list(range(EPOCHS + 1)):
        raise ValueError('incomplete BC run')
    epoch = 0 if untrained else EPOCHS
    row = rows[epoch]
    checksum = row['checkpoint_sha256']
    trainer = Trainer.restore(directory/f'epoch-{epoch:02d}.pt', checksum, manifest['dataset_sha256'])
    if (trainer.epoch != epoch or recipe(trainer.config) != manifest['recipe']
            or state_hash(trainer.policy) != row['policy_sha256']):
        raise ValueError('deployment checkpoint mismatch')
    return trainer.policy, dict(epoch=epoch, checkpoint_sha256=checksum, recipe=manifest['recipe'],
                                dataset_sha256=manifest['dataset_sha256'])
