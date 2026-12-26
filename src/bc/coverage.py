"""Offline observation coverage and confidence on exactly the visited inputs."""
from collections import Counter
from math import fsum

import torch

from .metrics import overlap


def record_predictions(rows, logits):
    """Attach scores from the original network, aligned to its per-tick forward calls."""
    if logits.shape != (len(rows), 6) or not torch.isfinite(logits).all():
        raise ValueError('expected one finite six-logit vector per action')
    z = logits.detach().double()
    logp = z.log_softmax(1)
    p = logp.exp()
    labels = torch.tensor([r['label'] for r in rows], dtype=torch.long)
    top = z.topk(2, dim=1).values
    for r, choice, prob, entropy, margin in zip(
            rows, z.argmax(1).tolist(), p.gather(1, labels[:, None]).flatten().tolist(),
            (-(p * logp).sum(1)).tolist(), (top[:, 0] - top[:, 1]).tolist(), strict=True):
        r.update(argmax_action=choice, executed_agrees=r['action'] == r['label'],
                 argmax_agrees=choice == r['label'], teacher_action_probability=prob,
                 entropy_nats=float(entropy), top_two_logit_margin=margin)


def weighted_scores(rows, keys):
    """Each repeated sampled decision contributes to its input's conditional mean."""
    counts = Counter(keys)
    values = {'executed_agreement': [r['action'] == r['label'] for r in rows]}
    if rows and 'argmax_action' in rows[0]:
        values['argmax_agreement'] = [r['argmax_agrees'] for r in rows]
        for field in ('teacher_action_probability', 'entropy_nats', 'top_two_logit_margin'):
            values[field] = [r[field] for r in rows]
    return dict(decisions=len(rows), unique_observations=len(counts),
                decision_weighted={k: fsum(v) / len(rows) for k, v in values.items()} if rows else None,
                unique_observation_weighted={
                    k: fsum(a / counts[key] for a, key in zip(v, keys, strict=True)) / len(counts)
                    for k, v in values.items()} if counts else None)


def coverage(reference, rows):
    """All, seen and unseen estimates against one explicitly named reference set."""
    x = torch.tensor([r['observation'] for r in rows], dtype=torch.float32).reshape(-1, 12)
    mask, counts = overlap(reference, x)
    keys = [r.tobytes() for r in x.numpy()]
    scores = dict(overlap=counts, all=weighted_scores(rows, keys))
    for group, selector in [('seen', mask), ('unseen', ~mask)]:
        indices = selector.nonzero().flatten().tolist()
        scores[group] = weighted_scores([rows[i] for i in indices], [keys[i] for i in indices])
    return scores
