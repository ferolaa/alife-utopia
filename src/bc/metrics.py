"""Decision-level diagnostics. Rows are teacher actions, columns are predictions."""
import torch

from brain import ACTIONS
from v2.care_task import direction


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def overlap(reference, query):
    """Exact float32 bit patterns, including signed zero. Preserve duplicate rows."""
    def keys(x):
        if x.dtype != torch.float32 or x.ndim != 2 or x.shape[1] != 12 or not torch.isfinite(x).all():
            raise ValueError('expected finite float32 policy inputs')
        return [row.tobytes() for row in x.contiguous().numpy()]

    known, rows = set(keys(reference)), keys(query)
    distinct = set(rows)
    mask = torch.tensor([row in known for row in rows], dtype=torch.bool)
    seen = int(mask.sum())
    return mask, dict(reference_rows=len(reference), reference_unique=len(known),
                      rows=len(rows), unique=len(distinct), seen=seen, unseen=len(rows)-seen,
                      unique_seen=len(known & distinct), unique_unseen=len(distinct - known),
                      seen_fraction=rate(seen, len(rows)))


def confusion(truth, prediction, size):
    if truth.shape != prediction.shape or truth.ndim != 1 or any(
            ((a < 0) | (a >= size)).any() for a in (truth, prediction)):
        raise ValueError('invalid classification inputs')
    return torch.bincount(size * truth + prediction, minlength=size**2).view(size, size)


def classification(truth, prediction, losses=None):
    matrix = confusion(truth, prediction, len(ACTIONS))
    support, predicted = matrix.sum(1).tolist(), matrix.sum(0).tolist()
    hits = matrix.diag().tolist()
    classes = {name: dict(support=n, predicted=p, correct=h,
                          precision=rate(h, p), recall=rate(h, n))
               for name, n, p, h in zip(ACTIONS, support, predicted, hits)}
    # Include stay/reproduce errors on every teacher movement.
    moves, guesses = sum(support[1:5]), sum(predicted[1:5])
    both, exact = int(matrix[1:5, 1:5].sum()), sum(hits[1:5])
    movement = dict(teacher_moves=moves, predicted_moves=guesses, both_move=both,
                    move_precision=rate(both, guesses), move_recall=rate(both, moves),
                    correct_direction=exact, accuracy=rate(exact, moves))
    result = dict(n=len(truth), correct=sum(hits), accuracy=rate(sum(hits), len(truth)),
                  actions=list(ACTIONS), confusion=matrix.tolist(), per_action=classes,
                  movement=movement)
    if losses is not None:
        result['cross_entropy'] = float(losses.double().mean()) if len(truth) else None
    return result


def conflict_targets(x):
    """Food and pup signals both present but their greedy actions differ."""
    goals = []
    for obs in x.tolist():
        food = direction(*obs[:2])
        care = direction(*obs[9:11])
        if obs[2] > 0 and obs[11] > 0 and food != care:
            goals.append((food, care))
        else:
            goals.append((-1, -1))
    return torch.tensor(goals, dtype=torch.long).reshape(-1, 2)


def conflict_report(targets, truth, prediction):
    def subset(mask):
        food, care = targets[mask].unbind(1)

        def choices(actions):
            a = actions[mask]
            return torch.where(a == food, 0, torch.where(a == care, 1, 2))

        table = confusion(choices(truth), choices(prediction), 3)
        n = int(mask.sum())
        hits = int((truth[mask] == prediction[mask]).sum())
        return dict(n=n, correct=hits, accuracy=rate(hits, n),
                    goals=['food', 'care', 'other'], goal_confusion=table.tolist())

    return dict(all=subset(targets[:, 0] >= 0), both_require_movement=subset((targets > 0).all(1)))


def diagnostics(truth, prediction, targets, *, losses=None, seen=None):
    result = dict(all=classification(truth, prediction, losses),
                  conflict=conflict_report(targets, truth, prediction))
    if seen is not None:
        for name, mask in (('seen', seen), ('unseen', ~seen)):
            result[name] = classification(truth[mask], prediction[mask],
                                          losses[mask] if losses is not None else None)
    return result
