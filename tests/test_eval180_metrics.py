import torch
import pytest
from extent.eval180_metrics import ce_kl, summarize


def test_same_model_has_zero_kl_and_correct_ce():
    torch.manual_seed(1)
    h=torch.randn(2,5,4); w=torch.randn(7,4); tokens=torch.randint(0,7,(2,5))
    result=ce_kl(h,h,w,w,tokens,tile=3)
    expected=torch.nn.functional.cross_entropy((h[:,:-1]@w.T).reshape(-1,7),tokens[:,1:].reshape(-1),reduction='sum')
    assert result['targets']==8
    assert result['ce_sum']==pytest.approx(expected.item(),abs=1e-5)
    assert result['kl_sum']==pytest.approx(0,abs=1e-6)


def test_weighted_aggregate_and_invalid_shapes():
    assert summarize([dict(targets=1,ce_sum=2,kl_sum=1),dict(targets=3,ce_sum=9,kl_sum=3)])['nll']==pytest.approx(2.75)
    with pytest.raises(ValueError): summarize([])
    with pytest.raises(ValueError): ce_kl(torch.randn(1,2,4),torch.randn(1,3,4),torch.randn(7,4),torch.randn(7,4),torch.ones(1,2,dtype=torch.long))
