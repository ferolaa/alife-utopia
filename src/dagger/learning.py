"""One immutable checkpoint per reporting interval, with continuation across rounds."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from bc.artifacts import frozen
from bc.metrics import conflict_targets, diagnostics, overlap
from bc.training import Config, Trainer, score
from v2.evaluation import state_hash

from .design import INTERVALS, SHUFFLE
from .storage import checkpoint, restore


def fingerprint(state):
    """Hash the values recursively, independently of PyTorch storage identifiers."""
    h = hashlib.sha256()

    def visit(x):
        h.update(type(x).__name__.encode() + b':')
        if torch.is_tensor(x):
            visit((str(x.dtype), tuple(x.shape)))
            h.update(x.detach().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x):
                visit(k)
                visit(x[k])
        elif isinstance(x, (tuple, list)):
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode())
        h.update(b'\0')

    visit(state)
    return h.hexdigest()


class Learner:
    def __init__(self, architecture, seed, identity):
        self.engine = Trainer(Config(architecture, seed, SHUFFLE), identity)
        self.permutation = torch.empty(0, dtype=torch.int32)
        self.cursor = 0
        self.presentations = 0

    @property
    def policy(self):
        return self.engine.policy

    def hashes(self):
        return dict(weights=state_hash(self.policy),
                    adam=fingerprint(self.engine.optimizer.state_dict()),
                    shuffle=fingerprint(self.engine.generator.get_state()),
                    order=fingerprint((self.permutation, self.cursor)))

    def save(self, aggregate_id):
        t = self.engine
        return checkpoint(dict(policy=t.policy.state_dict(), adam=t.optimizer.state_dict(),
                               rng=t.generator.get_state(), permutation=self.permutation,
                               cursor=self.cursor, interval=t.epoch, updates=t.updates,
                               presentations=self.presentations, aggregate=aggregate_id,
                               config=vars(t.config), dataset=t.dataset_sha256))

    @classmethod
    def load(cls, blob, config, identity, aggregate_id, interval, expected):
        data = restore(blob)
        if (data['dataset'] != identity or data['aggregate'] != aggregate_id
                or data['config'] != vars(Config(*config, SHUFFLE)) or data['interval'] != interval):
            raise ValueError('checkpoint provenance mismatch')
        obj = cls(*config, identity)
        t = obj.engine
        t.policy.load_state_dict(data['policy'])
        t.optimizer.load_state_dict(data['adam'])
        t.generator.set_state(data['rng'])
        obj.permutation, obj.cursor = data['permutation'], data['cursor']
        t.epoch, t.updates = interval, data['updates']
        obj.presentations = data['presentations']
        if obj.hashes() != expected or not 0 <= obj.cursor <= len(obj.permutation):
            raise ValueError('checkpoint state mismatch')
        return obj

    def check(self, plan, method, interval, n):
        budget = plan.budget(method, interval)
        if (self.engine.epoch != interval or n != budget['aggregate_rows']
                or self.engine.updates != budget['updates']
                or self.presentations != budget['presentations']
                or any(int(s['step']) != self.engine.updates
                       for s in self.engine.optimizer.state.values())):
            raise ValueError('inconsistent supervised budget')
        return budget

    def indices(self, n, count):
        pieces = []
        while count:
            if self.cursor == len(self.permutation):
                self.permutation = torch.randperm(n, generator=self.engine.generator).int()
                self.cursor = 0
            if len(self.permutation) != n:
                raise ValueError('permutation from wrong aggregate')
            take = min(count, n-self.cursor)
            pieces.append(self.permutation[self.cursor:self.cursor+take])
            self.cursor += take
            count -= take
        return torch.cat(pieces).long()

    def advance(self, plan, method, rows):
        t = self.engine
        interval = t.epoch+1
        n = len(rows.y)
        if n != plan.budget(method, interval)['aggregate_rows']:
            raise ValueError('unexpected aggregate size')
        if method == 'fixed' or interval <= INTERVALS:
            # Reuse the original full-epoch fit verbatim, including the short tail.
            t.step(rows.x, rows.y)
            self.presentations += n
        else:
            if t.epoch % INTERVALS == 0:
                self.permutation, self.cursor = torch.empty(0, dtype=torch.int32), 0
            t.policy.train()
            for count in plan.batches:
                ix = self.indices(n, count)
                t.optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(t.policy(rows.x[ix]), rows.y[ix])
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite loss')
                loss.backward()
                if not all(torch.isfinite(p.grad).all() for p in t.policy.parameters()):
                    raise FloatingPointError('nonfinite gradient')
                t.optimizer.step()
                t.updates += 1
                self.presentations += len(ix)
            t.epoch = interval
        self.check(plan, method, interval, n)


class Curves:
    """Fixed comparison sets across all models. These scores cannot select checkpoints."""
    def __init__(self, original, heldout):
        self.original, self.heldout = original, heldout
        self.train_goals = conflict_targets(original.x)
        self.held_goals = conflict_targets(heldout.x)
        self.original_seen = overlap(original.x, heldout.x)[0]
        keys = heldout.x.contiguous().numpy().view('V48').reshape(-1)
        _, groups = np.unique(keys, return_inverse=True)
        self.groups = torch.from_numpy(groups).long()
        self.visit_weights = 1/torch.bincount(self.groups).double()[self.groups]

    def weighted(self, predictions, mask):
        correct = (predictions == self.heldout.y).double()
        scores = {}
        for name, subset in [('all', torch.ones_like(mask)), ('seen', mask), ('unseen', ~mask)]:
            w, y = self.visit_weights[subset], correct[subset]
            scores[name] = dict(decisions=len(y), unique_observations=round(float(w.sum())),
                                decision_weighted=float(y.mean()) if len(y) else None,
                                unique_observation_weighted=float((w*y).sum()/w.sum()) if len(y) else None)
        return scores

    def measure(self, policy, aggregate):
        train = score(policy, self.original, self.train_goals)
        held = self.heldout
        with frozen(policy):
            logits = policy(held.x)
            losses = F.cross_entropy(logits, held.y, reduction='none')
            predictions = logits.argmax(1)
            report = diagnostics(held.y, predictions, self.held_goals,
                                 losses=losses, seen=self.original_seen)
            if aggregate is self.original:
                current = train['all']
            else:
                z = policy(aggregate.x)
                current = dict(n=len(z), accuracy=float((z.argmax(1) == aggregate.y).double().mean()),
                               cross_entropy=float(F.cross_entropy(z, aggregate.y)))
        current_seen = self.original_seen if aggregate is self.original else overlap(aggregate.x, held.x)[0]
        coverage = dict(original_training=self.weighted(predictions, self.original_seen),
                        model_training=self.weighted(predictions, current_seen))
        return dict(original=train, heldout=report, heldout_argmax=coverage, aggregate={
            k: current[k] for k in ('n', 'accuracy', 'cross_entropy')})
