import pytest
import torch
from extent.eval180_choices import result,score_continuation


def test_continuation_matches_dense_logits():
    torch.manual_seed(8)
    h=torch.randn(1,6,4);head=torch.randn(11,4);ids=torch.randint(0,11,(1,6))
    logits=h[:,1:5]@head.T
    expected=torch.log_softmax(logits,dim=-1).gather(-1,ids[:,2:6,None]).sum().item()
    assert score_continuation(h,head,ids,2,tile=2)==pytest.approx(expected,abs=1e-6)


def test_choice_normalization_and_invalid():
    r=result([-2.,-3.],[1,3],0)
    assert r['acc'] and not r['acc_norm']
    with pytest.raises(ValueError):result([-1.],[0],0)
