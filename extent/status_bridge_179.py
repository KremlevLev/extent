"""Read-only bridge from EXP179 journals to the existing Telegram status format."""
import json
import os
import time
from pathlib import Path

ROOT = Path('/data/workdir/_biometric-old/biometric-linking-guarded-v4/extent179-long')
TARGET = ROOT / 'exp179-live-status.json'


def build(root=ROOT):
    summary = json.loads((root/'exp179-summary.json').read_text())
    branches = {}; timestamps = [(root/'exp179-summary.json').stat().st_mtime]
    for arm in ('chunked', 'oracle64'):
        path = root/('exp179-'+arm+'.json')
        if not path.exists(): continue
        item = json.loads(path.read_text()); timestamps.append(path.stat().st_mtime)
        training = item.get('training', []); evaluations = item.get('validation', [])
        last = training[-1] if training else None
        row = dict(source_step=2502, step=2502+len(training), selected_batch=1,
                   accepted_input_tokens=len(training)*item['length'])
        if last:
            row['history'] = [dict(step=2502+last['step'], ce=last['loss'])]
        row['evaluations'] = [dict(step=2502+v['step'], panels={'D': {'nll':v['c4']}, 'E': {'nll':v['edu']}}) for v in evaluations]
        if item.get('saved_step') is not None: row['local_saved_step'] = item['saved_step']
        if item.get('status') == 'failed': row['failed'] = True
        branches[arm.upper()] = row
    status = summary.get('status', 'unknown')
    if status == 'preparing' and branches: status = 'running'
    pending = [arm for arm,row in branches.items() if row.get('local_saved_step') and not summary.get('arms',{}).get(arm.lower(),{}).get('remote')]
    return dict(status=status, contract=dict(experiment=179, batch=1, model=dict(sequence_length=128)), branches=branches, pending_slots=pending), max(timestamps)


def main():
    from filelock import FileLock, Timeout
    while True:
        try:
            result, modified = build()
            temp = TARGET.with_suffix('.bridge.tmp')
            temp.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
            os.replace(temp, TARGET)
            os.utime(TARGET, (modified, modified))
            lock = FileLock(str(ROOT/'server.lock'))
            try: lock.acquire(timeout=0)
            except Timeout: pass
            else:
                lock.release()
                break
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print('status_bridge_error', type(exc).__name__, flush=True)
        time.sleep(10)


if __name__ == '__main__': main()
