import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import engine_torch179 as runner


def test_atomic_report(tmp_path):
    path = tmp_path / 'summary.json'
    runner.write(path, {'status': 'running'})
    runner.write(path, {'status': 'completed'})
    assert json.loads(path.read_text()) == {'status': 'completed'}
    assert not list(tmp_path.glob('*.tmp'))


def test_report_upload_checks_exact_commit_and_bytes(tmp_path):
    runner.write(tmp_path / 'exp179-summary.json', {'status': 'completed'})
    payload = (tmp_path / 'exp179-summary.json').read_bytes()
    seen = {}
    class API:
        def __init__(self, token=None): pass
        def upload_file(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(oid='commit123')
    def download(**kwargs):
        seen['revision'] = kwargs['revision']
        target = tmp_path / 'downloaded.json'
        target.write_bytes(payload)
        return str(target)
    class Policy:
        def call(self, fn, **kwargs): return fn(**kwargs)
    with patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(HfApi=API, hf_hub_download=download)}):
        result = runner.upload_and_verify(tmp_path, tmp_path, Policy())
    assert seen['revision'] == 'commit123'
    assert result['sha256'] == hashlib.sha256(payload).hexdigest()


def test_report_upload_rejects_mismatch(tmp_path):
    runner.write(tmp_path / 'exp179-summary.json', {'status': 'completed'})
    class API:
        def __init__(self, token=None): pass
        def upload_file(self, **kwargs): return SimpleNamespace(oid='commit123')
    def download(**kwargs):
        target = tmp_path / 'bad.json'; target.write_text('{}'); return str(target)
    class Policy:
        def call(self, fn, **kwargs): return fn(**kwargs)
    with patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(HfApi=API, hf_hub_download=download)}):
        try:
            runner.upload_and_verify(tmp_path, tmp_path, Policy())
        except ValueError as exc:
            assert 'SHA mismatch' in str(exc)
        else:
            raise AssertionError('Wrong remote bytes were accepted')
