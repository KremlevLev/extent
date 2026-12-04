"""Prepare pinned panels and compare three historical checkpoints sequentially.

Run only on an authorized GPU session. Does not train or mutate checkpoints.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from engine_eval180 import digest,atomic

REPO='levkremlev888/extent'
TEACHER='Qwen/Qwen3-1.7B-Base'
REVISION='ea980cb0a6c2ae4b936e82123acc929f1cec04c1'
CHECKPOINTS={
 'source':('experiments/exp176-paired-precision-v1/fp32/CURRENT.pt','d62339838b407ffbc332e4d96df699aa7810a980110df3b84631359945acc71b','51622cd35a33f79cf283c0d21dc9be961d38d8de'),
 'chunked':('experiments/exp179-recurrence-v1/e683664b614152dda6e1/chunked/CURRENT.pt','d8928608ba877b416f086e598a876d365954fcc7b25251631d528e2b95a53a6b','95516e546fbaaa591f7835b86a9dfd4d03818102'),
 'oracle64':('experiments/exp179-recurrence-v1/e683664b614152dda6e1/oracle64/CURRENT.pt','09e176e42b70d12f280e217669e57e4de99df1a6c555b2158a4ca073721f027d','d50f0d5c3838830bf14c91246a1d15531f13de69')}


def download_checkpoint(policy, download, *, deadline, stop_file, **kwargs):
    """Retry the specific Xet response-stream failure; retain all other errors."""
    attempt=0
    while True:
        if Path(stop_file).exists():raise InterruptedError('STOP while downloading')
        if time.time()>=deadline:raise TimeoutError('checkpoint download deadline')
        try:return policy.call(download,**kwargs)
        except OSError as exc:
            if 'error decoding response body' not in str(exc).lower():raise
            attempt+=1
            delay=min(120,10*2**min(attempt-1,4))
            print('checkpoint_stream_retry attempt='+str(attempt)+' wait='+str(delay),flush=True)
            until=min(time.time()+delay,deadline)
            while time.time()<until:
                if Path(stop_file).exists():raise InterruptedError('STOP while waiting to retry')
                time.sleep(min(2,until-time.time()))


def notify(message):
    try:
        from extent.notifications import send_telegram_message
        send_telegram_message('Extent EXP180: '+message)
    except Exception as exc:print('notification_error',type(exc).__name__,flush=True)


def upload_summary(work,root,policy):
    from huggingface_hub import HfApi,hf_hub_download
    summary=work/'exp180-summary.json';sha=digest(summary)
    name='experiments/exp180-quality-v1/'+hashlib.sha256(str(work).encode()).hexdigest()[:20]+'/summary.json'
    repo=os.environ.get('EXTENT_HF_CHECKPOINT_REPO',REPO)
    commit=policy.call(HfApi(token=os.environ.get('HF_TOKEN')).upload_file,path_or_fileobj=str(summary),path_in_repo=name,repo_id=repo,repo_type='dataset',commit_message='EXP180 quality results')
    downloaded=policy.call(hf_hub_download,repo_id=repo,repo_type='dataset',filename=name,revision=commit.oid,local_dir=str(root/'report-verification'),token=os.environ.get('HF_TOKEN'),force_download=True)
    if digest(downloaded)!=sha:raise ValueError('remote report checksum differs')
    return dict(file=name,commit=commit.oid,sha256=sha)


def prepare(work,teacher_dir,edu,c4,limit,context,windows,policy):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    from extent.quality_benchmark_156 import TASKS,format_doc,stable_order,balanced_mmlu,interleave
    tokenizer=AutoTokenizer.from_pretrained(teacher_dir,local_files_only=True,trust_remote_code=False)
    pins=json.loads((Path(__file__).parent/'results/EXP-156-data-pin.json').read_text())
    tasks={};panels={'edu':np.fromfile(edu,dtype='<i4')[:context*windows], 'c4':np.fromfile(c4,dtype='<i4')[:context*windows]}
    for task in TASKS:
        pin=pins[task];file=Path(policy.call(hf_hub_download,repo_id=pin['repo'],filename=pin['file'],revision=pin['revision'],repo_type='dataset',cache_dir=str(work/'hf-data')))
        if digest(file)!=pin['sha256']:raise ValueError('dataset SHA mismatch: '+task)
        rows=[format_doc(task,doc,i) for i,doc in enumerate(pq.read_table(file).to_pylist())]
        tasks[task]=(balanced_mmlu(rows) if task=='mmlu' else stable_order(rows))[:limit]
    for name in ('english_stories','russian_wikipedia'):
        pin=pins[name];file=Path(policy.call(hf_hub_download,repo_id=pin['repo'],filename=pin['file'],revision=pin['revision'],repo_type='dataset',cache_dir=str(work/'hf-data')))
        if digest(file)!=pin['sha256']:raise ValueError('dataset SHA mismatch: '+name)
        ids=[]
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128,columns=['text']):
            for doc in batch.to_pylist():
                encoded=tokenizer.encode(doc['text'],add_special_tokens=False)
                if len(encoded)<64:continue
                ids.extend(encoded+[tokenizer.eos_token_id])
                if len(ids)>=context*windows:break
            if len(ids)>=context*windows:break
        panels[name]=np.asarray(ids[:context*windows],dtype=np.int32)
    if any(len(a)<context*windows for a in panels.values()):raise ValueError('not enough validation tokens')
    np.savez(work/'panels.npz',**panels)
    atomic(work/'jobs.json',interleave(tasks))
    return digest(work/'panels.npz'),digest(work/'jobs.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir',required=True);p.add_argument('--edu-validation');p.add_argument('--c4-validation')
    p.add_argument('--device',choices=('cuda','xla'),default='cuda')
    p.add_argument('--smoke',action='store_true',help='evaluate only source with the explicitly supplied small panel/task limits')
    p.add_argument('--max-hours',type=float,default=21);p.add_argument('--context',type=int,default=1024);p.add_argument('--windows',type=int,default=32);p.add_argument('--max-per-task',type=int,default=250)
    a=p.parse_args()
    if bool(a.edu_validation)!=bool(a.c4_validation) or (a.device=='cuda' and not a.edu_validation):
        p.error('supply both validation files, or use XLA with pinned HF validation files')
    if min(a.max_hours,a.windows,a.max_per_task)<=0 or a.context<2:raise ValueError('invalid budget')
    from filelock import FileLock
    from extent.weekend_storage_176 import disk_guard,create_ram_workspace,verify_owned
    from extent.broad_corpus import PackedCorpus
    from extent.hf_download_retry import DownloadPolicy
    from huggingface_hub import snapshot_download,hf_hub_download
    work=Path(a.work_dir).resolve();work.mkdir(parents=True,exist_ok=True);end=time.time()+a.max_hours*3600
    with FileLock(str(work/'server.lock'),timeout=0):
        # Kaggle writes only reports and small benchmark inputs to working storage.
        # Checkpoints and model weights are staged in the owned RAM workspace.
        disk_guard(work, 2 if a.device == 'xla' else 30)
        root=create_ram_workspace(work)
        policy=DownloadPolicy(root/'transport',deadline=end-900)
        os.environ.update(HF_HOME=str(root/'hf-cache'),HF_XET_CACHE=str(root/'xet'),TMPDIR=str(root/'tmp'),USE_TORCH='1',USE_TF='0',USE_FLAX='0')
        (root/'tmp').mkdir(exist_ok=True);notify('started; paired benchmarks')
        summary=dict(status='preparing',roles={},limitations='zero-shot EXP156 templates, not official lm-eval; no training')
        atomic(work/'exp180-summary.json',summary)
        atomic(work/'exp180-status.json',dict(status='preparing',contract=dict(experiment=180),branches={}))
        try:
            import tempfile
            from extent.status_autostart import ensure_listener
            old_tempdir=tempfile.tempdir;old_tmpdir=os.environ.get('TMPDIR')
            try:
                tempfile.tempdir='/tmp';os.environ['TMPDIR']='/tmp'
                ensure_listener(work,'exp180-status.json')
            finally:
                tempfile.tempdir=old_tempdir
                if old_tmpdir is None:os.environ.pop('TMPDIR',None)
                else:os.environ['TMPDIR']=old_tmpdir
        except Exception as exc: print('status_bot_error',type(exc).__name__,flush=True)
        try:
            if a.edu_validation:
                edu_path=Path(a.edu_validation).resolve();c4_path=Path(a.c4_validation).resolve()
                if edu_path.name!='validation.bin' or c4_path.name!='validation.bin':raise ValueError('expected corpus validation.bin files')
                expected=json.loads((Path(__file__).parent/'results/EXP-176-source-reference.json').read_text())
                if PackedCorpus(edu_path.parent).identity!=expected['corpus_identity']:raise ValueError('Edu corpus identity mismatch')
                PackedCorpus(c4_path.parent)
            else:
                from extent.quality_172 import REVISION as data_revision
                prefix='experiments/exp169-data-c4-edu600m-v1/'
                def fetch(name):
                    return Path(policy.call(hf_hub_download,repo_id=REPO,repo_type='dataset',
                        revision=data_revision,filename=prefix+name,local_dir=str(root/'validation')))
                inventory=json.loads(fetch('inventory.json').read_text())['files']
                def panel(name):
                    path=fetch(name)
                    if digest(path)!=inventory[name]['sha256']:raise ValueError('validation SHA mismatch '+name)
                    return path
                edu_path=panel('data-pack-edu-600m/validation.bin')
                c4_path=panel('data-pack/validation.bin')
            teacher_dir=root/'teacher'
            policy.call(snapshot_download,repo_id=TEACHER,revision=REVISION,local_dir=str(teacher_dir),allow_patterns=['*.json','*.safetensors','*.model','*.txt'],token=os.environ.get('HF_TOKEN'))
            prep_contract=dict(context=a.context,windows=a.windows,max_per_task=a.max_per_task,
                               edu_sha256=digest(edu_path),c4_sha256=digest(c4_path),teacher_revision=REVISION)
            prep_path=work/'preparation.json'
            if prep_path.exists():
                previous=json.loads(prep_path.read_text())
                if previous['contract']!=prep_contract:raise ValueError('preparation contract changed')
                panel_sha=digest(work/'panels.npz');job_sha=digest(work/'jobs.json')
                if (panel_sha,job_sha)!=(previous['panels_sha256'],previous['jobs_sha256']):raise ValueError('prepared data checksum mismatch')
            else:
                panel_sha,job_sha=prepare(work,teacher_dir,edu_path,c4_path,a.max_per_task,a.context,a.windows,policy)
                atomic(prep_path,dict(contract=prep_contract,panels_sha256=panel_sha,jobs_sha256=job_sha))
            checkpoints=list(CHECKPOINTS.items())[:1] if a.smoke else list(CHECKPOINTS.items())
            for index,(role,(filename,sha,revision)) in enumerate(checkpoints):
                if (work/'STOP').exists() or time.time()>end-900:break
                local=Path(download_checkpoint(policy,hf_hub_download,deadline=end-900,stop_file=work/'STOP',repo_id=REPO,repo_type='dataset',filename=filename,revision=revision,local_dir=str(root/role),token=os.environ.get('HF_TOKEN')))
                if digest(local)!=sha:raise ValueError('checkpoint SHA mismatch '+role)
                duration=max(0.01,(end-900-time.time())/(len(checkpoints)-index)/3600)
                cmd=[sys.executable,'-u','-m','engine_eval180','--work-dir',str(work/role),'--teacher-dir',str(teacher_dir),'--checkpoint',str(local),'--checkpoint-sha256',sha,'--panels',str(work/'panels.npz'),'--panels-sha256',panel_sha,'--jobs',str(work/'jobs.json'),'--jobs-sha256',job_sha,'--context',str(a.context),'--windows',str(a.windows),'--max-hours',str(duration),'--stop-file',str(work/'STOP'),'--status-file',str(work/'exp180-status.json'),'--role',role]
                cmd.extend(['--device',a.device])
                try:
                    result=subprocess.run(cmd,check=False,timeout=max(1,end-900-time.time()))
                    code=result.returncode
                except subprocess.TimeoutExpired:
                    code=124
                report=work/role/'exp180.json';summary['roles'][role]=dict(returncode=code,report=str(report))
                if report.exists():summary['roles'][role]['result']=json.loads(report.read_text())
                atomic(work/'exp180-summary.json',summary)
                if code==124:break
                if code:raise RuntimeError(role+' evaluation failed')
            summary['status']='completed' if len(summary['roles'])==len(checkpoints) and all(x.get('result',{}).get('status')=='completed' for x in summary['roles'].values()) else 'partial'
            atomic(work/'exp180-status.json',dict(status=summary['status'],contract=dict(experiment=180),branches={k:dict(step=len(v.get('result',{}).get('items',{}))) for k,v in summary['roles'].items()}))
            atomic(work/'exp180-summary.json',summary)
            try:
                remote=upload_summary(work,root,DownloadPolicy(root/'transport',deadline=end-30))
                atomic(work/'exp180-upload.json',remote)
                try:
                    owned=verify_owned(root)
                    if any(path.is_symlink() for path in owned.rglob('*')):raise ValueError('symlink prevents cleanup')
                    shutil.rmtree(owned);(work/'ram-workspace.json').unlink(missing_ok=True)
                    atomic(work/'exp180-cleanup.json',dict(status='verified_and_removed',report=remote))
                    notify(summary['status']+'; report verified on HF; RAM cleaned')
                except Exception as exc:
                    atomic(work/'exp180-cleanup.json',dict(status='retained',error_type=type(exc).__name__))
                    notify(summary['status']+'; report verified; RAM retained')
            except Exception as exc:
                atomic(work/'exp180-upload.json',dict(status='failed',error_type=type(exc).__name__))
                notify(summary['status']+'; HF upload failed; local results and RAM retained')
        except BaseException as exc:
            atomic(work/'exp180-status.json',dict(status='failed',contract=dict(experiment=180),branches={}))
            summary.update(status='failed',error_type=type(exc).__name__,traceback=traceback.format_exc());atomic(work/'exp180-summary.json',summary);notify('failed; inspect logs; RAM retained');raise


if __name__=='__main__':main()
