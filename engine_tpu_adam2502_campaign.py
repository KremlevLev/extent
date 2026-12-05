"""Configurable supervisor for the existing EXP175 TPU worker.

Compares preserved and reset Adam from the verified EXP176 step2502 source.
"""
import argparse
import json
import os
import sys
import time
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    from engine_tpu173 import environment, wait_child
    from engine_tpu169 import ram_root
    from extent.broad_corpus import write_json
    from filelock import FileLock
    from extent.notifications import send_telegram_message

    hours = float(config['hours'])
    reserve = float(config.get('save_reserve_minutes', 18))
    branches = config['branches']
    run_id = config['run_id']
    resume = config.get('resume', False)
    if not isinstance(resume, bool):
        raise ValueError('resume must be boolean')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}', run_id):
        raise ValueError('run_id must contain only letters, digits, underscore or hyphen')
    if not 0 < hours <= 12 or not 10 <= reserve <= 60 or not branches:
        raise ValueError('Invalid session budget or branches')
    names = [entry['arm'] for entry in branches]
    if len(set(names)) != len(names) or any(x not in ('saved', 'reset') for x in names):
        raise ValueError('Each arm must be unique and supported by EXP175')
    if any(entry.get('batch', 8) not in (4, 8) or not 1 <= int(entry['steps']) <= 10000000 for entry in branches):
        raise ValueError('Invalid batch or step target')
    root = Path(config['work_dir']).resolve()
    output = Path(config['output_dir']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + hours * 3600
    work_deadline = deadline - reserve * 60
    report_path = output / 'tpu-campaign.json'
    report = dict(status='preparing', source='EXP176 FP32 step2502', run_id=run_id,
                  optimizer='saved vs reset Adam', branches=[], config=config)
    def notify(message):
        try:
            send_telegram_message('Extent TPU campaign: ' + message)
        except Exception as exc:
            print('notification_error', type(exc).__name__, flush=True)
    base = [sys.executable, '-u', '-m', 'engine_tpu_adam2502', '--work-dir', str(root),
            '--deadline', str(deadline), '--work-deadline', str(work_deadline)]
    with FileLock(str(root / 'server.lock'), timeout=0):
        try:
            if (root / 'STOP').exists() or (root / 'states').exists():
                raise ValueError('Use a fresh work directory')
            report['resources'] = ram_root(root)
            write_json(report_path, report)
            os.environ.setdefault('EXTENT_HF_CHECKPOINT_REPO', 'levkremlev888/extent')
            os.environ['EXTENT_TPU_CAMPAIGN_PREFIX'] = 'experiments/tpu-campaign-v1/' + run_id
            os.environ.update(environment(root, 'cpu'))
            os.environ['EXTENT_HF_DOWNLOAD_DEADLINE_UNIX'] = str(work_deadline)
            os.environ['EXTENT_HF_SAVE_DEADLINE_UNIX'] = str(deadline - 60)
            notify('started')
            prep = wait_child(base + ['--stage', 'prepare'], root, output / 'prepare.log',
                              min(1800, max(1, work_deadline - time.time())), label='TPU campaign')
            report['preparation'] = prep
            if prep['returncode'] != 0:
                raise RuntimeError('Preparation failed, see prepare.log')
            # Download directly to owned RAM, preserving checkpoint SHA.
            from huggingface_hub import hf_hub_download
            from extent.broad_corpus import digest_file
            from extent.hf_download_retry import DownloadPolicy
            source_dir = root / 'source2502'
            source_dir.mkdir(exist_ok=True)
            policy = DownloadPolicy(root / 'transport', deadline=work_deadline)
            source = policy.call(hf_hub_download, repo_id=os.environ['EXTENT_HF_CHECKPOINT_REPO'],
                repo_type='dataset', filename='experiments/exp176-paired-precision-v1/fp32/CURRENT.pt',
                revision='51622cd35a33f79cf283c0d21dc9be961d38d8de', local_dir=str(source_dir))
            source = Path(source)
            if digest_file(source) != 'd62339838b407ffbc332e4d96df699aa7810a980110df3b84631359945acc71b':
                raise ValueError('Source checkpoint checksum mismatch')
            source.replace(source_dir / 'CURRENT.pt')
            os.environ.update(environment(root, 'tpu,cpu'))
            os.environ['USE_TORCH'] = '1'
            from extent.hf_artifact_sync import artifact_config_from_env, restore_artifact
            hub = artifact_config_from_env(include_kaggle_secrets=False)
            if hub is None:
                raise ValueError('HF credentials required for durable continuation')
            for arm in names:
                probe = output / ('remote-' + arm + '-checkpoint.json')
                exists = restore_artifact(probe, os.environ['EXTENT_TPU_CAMPAIGN_PREFIX'] + '/' + arm + '/checkpoint.json', hub)
                if exists != resume:
                    raise ValueError(('Remote checkpoint missing for resume: ' if resume else 'Remote checkpoint already exists; choose new run_id: ') + arm)
            report['status'] = 'running'
            write_json(report_path, report)
            for index, entry in enumerate(branches):
                if (root / 'STOP').exists() or time.time() >= work_deadline:
                    break
                arm = entry['arm']
                branch_end = time.time() + (deadline - time.time()) / (len(branches) - index)
                branch_work_end = branch_end - reserve * 60
                if branch_work_end <= time.time():
                    break
                path = output / ('branch-' + arm + '.json')
                branch_base = [sys.executable, '-u', '-m', 'engine_tpu_adam2502', '--work-dir', str(root),
                               '--deadline', str(branch_end), '--work-deadline', str(branch_work_end)]
                branch = dict(arm=arm, mode='resume' if resume else 'fresh')
                if not resume:
                    cmd = branch_base + ['--stage', 'pilot', '--arm', arm,
                                  '--batch', str(entry.get('batch', 8)), '--steps', str(entry['steps']),
                                  '--report', str(path)]
                    result = wait_child(cmd, root, output / ('branch-' + arm + '.log'),
                                        max(1, branch_end-time.time()-30), label='TPU campaign')
                    branch.update(returncode=result['returncode'],
                                  report=json.loads(path.read_text()) if path.exists() else None)
                report['branches'].append(branch)
                write_json(report_path, report)
                if not resume and result['returncode'] != 0:
                    raise RuntimeError('Worker failed: ' + arm)
                if not resume and (not branch['report'] or branch['report'].get('status') != 'pilot_completed'):
                    raise RuntimeError('Pilot did not finish: ' + arm)
                path = output / ('continue-' + arm + '.json')
                cmd = branch_base + ['--stage', 'continue', '--arm', arm,
                                     '--batch', str(entry.get('batch', 8)),
                                     '--steps', str(entry['steps']), '--report', str(path)]
                result = wait_child(cmd, root, output / ('continue-' + arm + '.log'),
                                    max(1, branch_end-time.time()-30), label='TPU campaign')
                branch['continuation'] = json.loads(path.read_text()) if path.exists() else None
                write_json(report_path, report)
                if result['returncode'] != 0 or not branch['continuation'] or not branch['continuation'].get('hf_verified'):
                    raise RuntimeError('Continuation not verified on HF: ' + arm)
            report['status'] = 'partial' if len(report['branches']) != len(branches) else 'completed'
            report['storage'] = 'Continuation checkpoints verified on HF'
        except Exception as exc:
            report.update(status='failed', error=dict(type=type(exc).__name__, message=str(exc)))
        finally:
            write_json(report_path, report)
            notify(report['status'])
    return report


if __name__ == '__main__':
    result = main()
    if result.get('status') == 'failed':
        raise SystemExit(1)
