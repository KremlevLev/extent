"""Run bounded EXP180 benchmark followed by a validated EXP178-style training pair."""
import argparse,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from engine_eval180 import atomic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir',required=True);p.add_argument('--corpus',required=True);p.add_argument('--c4',required=True)
    p.add_argument('--hours',type=float,default=21);p.add_argument('--until');p.add_argument('--benchmark-hours',type=float,default=9)
    p.add_argument('--memory-gib',type=float,default=85)
    a=p.parse_args()
    deadline=datetime.fromisoformat(a.until).timestamp() if a.until else time.time()+a.hours*3600
    if a.until and datetime.fromisoformat(a.until).tzinfo is None:raise ValueError('deadline must include timezone')
    if deadline-time.time() <= (a.benchmark_hours+2)*3600 or a.benchmark_hours<1:raise ValueError('insufficient training reserve')
    root=Path(a.work_dir).resolve();root.mkdir(parents=True,exist_ok=True)
    state=dict(status='benchmark',deadline=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),training='not_started')
    atomic(root/'session-status.json',state)
    benchmark=root/'benchmark';training=root/'training'
    cmd=[sys.executable,'-u','-m','engine_benchmark180','--work-dir',str(benchmark),'--edu-validation',str(Path(a.corpus)/'validation.bin'),'--c4-validation',str(Path(a.c4)/'validation.bin'),'--max-hours',str(a.benchmark_hours)]
    try:
        proc=subprocess.run(cmd,check=False,timeout=max(1,deadline-time.time()-5400))
        if proc.returncode:raise RuntimeError('benchmark failed; refusing automatic training')
        report=json.loads((benchmark/'exp180-summary.json').read_text())
        cleanup=json.loads((benchmark/'exp180-cleanup.json').read_text())
        if report['status'] not in ('completed','partial') or cleanup.get('status')!='verified_and_removed':
            raise RuntimeError('benchmark report not safely verified and cleaned; training not started')
        if (benchmark/'STOP').exists() or (root/'STOP').exists():
            state.update(status='stopped',training='not_started');return
        if deadline-time.time()<7200:raise RuntimeError('not enough remaining time for training and saves')
        training.mkdir(exist_ok=True)
        until=datetime.fromtimestamp(deadline,timezone.utc).isoformat()
        cmd=[sys.executable,'-u','-m','engine_torch181','--work-dir',str(training),'--until',until,'--corpus',a.corpus,'--c4',a.c4,'--memory-gib',str(a.memory_gib),'--save-reserve-minutes','25']
        state.update(status='training',training='starting');atomic(root/'session-status.json',state)
        proc=subprocess.run(cmd,check=False,timeout=max(1,deadline-time.time()-30))
        if proc.returncode:raise RuntimeError('training failed; inspect training reports')
        state.update(status='finished',training='finished')
    except BaseException as exc:
        state.update(status='failed',error=type(exc).__name__,message=str(exc)[:500]);raise
    finally:atomic(root/'session-status.json',state)


if __name__=='__main__':main()
