import json
from unittest.mock import patch

import pytest
import engine_tpu_campaign as campaign


@pytest.mark.parametrize('bad', ['../escape', 'a/b', '', 'bad space'])
def test_rejects_unsafe_remote_run_ids(tmp_path, bad):
    config = dict(hours=9, run_id=bad, work_dir=str(tmp_path/'work'),
                  output_dir=str(tmp_path/'out'), branches=[dict(arm='ce', steps=64)])
    path = tmp_path/'config.json'
    path.write_text(json.dumps(config))
    with patch('sys.argv', ['engine_tpu_campaign', '--config', str(path)]):
        with pytest.raises(ValueError, match='run_id'):
            campaign.main()


def test_rejects_duplicate_arms(tmp_path):
    config = dict(hours=9, run_id='test', work_dir=str(tmp_path/'work'),
                  output_dir=str(tmp_path/'out'), branches=[dict(arm='ce', steps=64)]*2)
    path = tmp_path/'config.json'
    path.write_text(json.dumps(config))
    with patch('sys.argv', ['engine_tpu_campaign', '--config', str(path)]):
        with pytest.raises(ValueError, match='unique'):
            campaign.main()
