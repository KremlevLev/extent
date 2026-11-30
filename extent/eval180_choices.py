"""Deterministic teacher-forced multiple-choice scoring for EXP180."""
import torch
from torch.nn import functional as F


def score_continuation(hidden, head, ids, start, tile=32):
    """Sum continuation log probabilities; start is first continuation token."""
    if ids.ndim != 2 or ids.shape[0] != 1 or hidden.shape[:2] != ids.shape:
        raise ValueError('expected aligned single sequence')
    if not 1 <= start < ids.shape[1] or tile < 1:
        raise ValueError('empty continuation or invalid tile')
    total=0.0
    for left in range(start,ids.shape[1],tile):
        right=min(ids.shape[1],left+tile)
        logits=F.linear(hidden[:,left-1:right-1],head).float()
        total+=float(F.log_softmax(logits,dim=-1).gather(-1,ids[:,left:right,None]).sum())
    return total


def result(scores, lengths, gold):
    if not scores or len(scores)!=len(lengths) or any(n<=0 for n in lengths) or not 0<=gold<len(scores):
        raise ValueError('invalid choices')
    best=max(range(len(scores)),key=lambda i:scores[i])
    normalized=max(range(len(scores)),key=lambda i:scores[i]/lengths[i])
    return dict(scores=scores, lengths=lengths, prediction=best, gold=gold,
                acc=best==gold, prediction_normalized=normalized, acc_norm=normalized==gold)
