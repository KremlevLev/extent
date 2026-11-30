"""Streaming, token-weighted next-token evaluation primitives for EXP180."""
import torch
from torch.nn import functional as F


def ce_kl(student_hidden, teacher_hidden, student_head, teacher_head, tokens, tile=32):
    """Return CE and forward KL sums over identical next-token targets."""
    if student_hidden.shape[:2] != tokens.shape or teacher_hidden.shape[:2] != tokens.shape:
        raise ValueError('token and hidden shapes differ')
    if tokens.shape[1] < 2 or tile < 1:
        raise ValueError('need at least two tokens and positive tile')
    s=student_hidden[:,:-1].reshape(-1,student_hidden.shape[-1])
    t=teacher_hidden[:,:-1].reshape(-1,teacher_hidden.shape[-1])
    targets=tokens[:,1:].reshape(-1)
    ce=kl=0.0
    for start in range(0, targets.numel(), tile):
        sl=F.linear(s[start:start+tile],student_head).float()
        tl=F.linear(t[start:start+tile],teacher_head).float()
        ls=F.log_softmax(sl,dim=-1); lt=F.log_softmax(tl,dim=-1)
        ce+=float(F.nll_loss(ls,targets[start:start+tile],reduction='sum'))
        kl+=float((lt.exp()*(lt-ls)).sum())
    return dict(ce_sum=ce,kl_sum=kl,targets=targets.numel())


def summarize(rows):
    count=sum(x['targets'] for x in rows)
    if count <= 0: raise ValueError('no target tokens')
    return dict(targets=count,nll=sum(x['ce_sum'] for x in rows)/count,
                forward_kl=sum(x['kl_sum'] for x in rows)/count)
