import time
from unittest.mock import patch
import pytest
import engine_benchmark180 as module


class Policy:
    def call(self,fn,**kwargs):return fn(**kwargs)


def test_transient_xet_stream_failure_retries(tmp_path):
    calls=[]
    def download(**kwargs):
        calls.append(1)
        if len(calls)==1:raise OSError('I/O error: error decoding response body')
        return 'verified-later'
    with patch.object(module.time,'sleep',lambda _:None),patch.object(module.time,'time',side_effect=[0,0,20,20]):
        assert module.download_checkpoint(Policy(),download,deadline=100,stop_file=tmp_path/'STOP')=='verified-later'
    assert len(calls)==2


def test_unrelated_io_error_is_not_retried(tmp_path):
    def download(**kwargs):raise OSError('No space left on device')
    with pytest.raises(OSError,match='No space'):
        module.download_checkpoint(Policy(),download,deadline=time.time()+30,stop_file=tmp_path/'STOP')
