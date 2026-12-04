"""Paired held-out CE/KL comparison for pinned Qwen and Torch checkpoints.

No training. Inputs and checkpoints must be prepared explicitly beforehand.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir',required=True);p.add_argument('--teacher-dir',required=True)
    p.add_argument('--checkpoint',required=True,help='torch CURRENT.pt')
    p.add_argument('--checkpoint-sha256',required=True);p.add_argument('--panels',required=True,help='npz of integer token arrays')
    p.add_argument('--panels-sha256',required=True);p.add_argument('--context',type=int,default=1024)
    p.add_argument('--jobs',required=True,help='JSON list of pinned, preformatted multiple-choice questions')
    p.add_argument('--jobs-sha256',required=True)
    p.add_argument('--windows',type=int,default=128);p.add_argument('--tile',type=int,default=32)
    p.add_argument('--max-hours',type=float,default=10);p.add_argument('--device',default='cuda')
    p.add_argument('--stop-file')
    p.add_argument('--status-file');p.add_argument('--role',default='student')
    a=p.parse_args()
    if min(a.context-1,a.windows,a.tile,a.max_hours)<=0:raise ValueError('invalid evaluation settings')
    if digest(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('checkpoint SHA mismatch')
    if digest(a.panels)!=a.panels_sha256:raise ValueError('panels SHA mismatch')
    if digest(a.jobs)!=a.jobs_sha256:raise ValueError('jobs SHA mismatch')
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from transformers import AutoTokenizer
    from extent.torch_continue_176 import FullStudent,load_config
    from extent.eval180_metrics import ce_kl,summarize
    from torch.utils.checkpoint import checkpoint
    import types
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if a.device=='xla':
        import torch_xla
        import torch_xla.runtime as xr
        if xr.device_type()!='TPU':raise RuntimeError('PJRT TPU required')
        if xr.addressable_device_count()<2:raise RuntimeError('At least two addressable TPU devices required')
        teacher_device=str(torch_xla.device(1))
        a.device=str(torch_xla.device())
    else:
        teacher_device=a.device
    work=Path(a.work_dir);work.mkdir(parents=True,exist_ok=True)
    teacher_files=sorted(p for p in Path(a.teacher_dir).iterdir() if p.is_file() and (p.suffix in ('.json','.safetensors','.model') or p.name in ('vocab.txt','merges.txt')))
    if not any(p.suffix=='.safetensors' for p in teacher_files):raise ValueError('teacher weights missing')
    teacher_identity={p.name:digest(p) for p in teacher_files}
    contract=dict(checkpoint_sha256=a.checkpoint_sha256,panels_sha256=a.panels_sha256,jobs_sha256=a.jobs_sha256,context=a.context,windows=a.windows,tile=a.tile,teacher_identity=teacher_identity,backend=a.device.split(':')[0])
    output=work/'exp180.json'
    state=json.loads(output.read_text()) if output.exists() else dict(contract=contract,status='running',items={})
    if state['contract']!=contract:raise ValueError('resume contract changed')
    saved=torch.load(a.checkpoint,map_location='cpu',mmap=True,weights_only=True)
    student=FullStudent(load_config(a.teacher_dir),backend='chunked');student.load_state_dict(saved['model'],strict=True,assign=True);student.to(a.device).eval();del saved
    def hidden(self,tokens):
        h=self.qwen.embed_tokens(tokens);pos=torch.arange(tokens.shape[1],device=tokens.device)[None];rope=self.qwen.rotary_emb(h,pos)
        for i,layer in enumerate(self.qwen.layers):h=self.block(h,layer,None if i in self.retained else self.mixers[str(i)],pos,rope)
        return self.qwen.norm(h)
    student.hidden=types.MethodType(hidden,student)
    teacher=AutoModelForCausalLM.from_pretrained(a.teacher_dir,local_files_only=True,torch_dtype=torch.float32,attn_implementation='sdpa').to(teacher_device).eval()
    tokenizer=AutoTokenizer.from_pretrained(a.teacher_dir,local_files_only=True,trust_remote_code=False)
    jobs=json.loads(Path(a.jobs).read_text(encoding='utf-8'))
    panels=np.load(a.panels,allow_pickle=False);end=time.monotonic()+a.max_hours*3600
    def publish():
        atomic(output,state)
        if a.status_file:
            counts={}
            for item in state['items'].values():
                key=item.get('panel',item.get('task','unknown'));counts[key]=counts.get(key,0)+1
            atomic(Path(a.status_file),dict(status=state['status'],contract=dict(experiment=180),
                branches={a.role:dict(step=len(state['items']))},evaluation_counts=counts))
    state['status']='running';publish()
    try:
        with torch.no_grad():
            for name in sorted(panels.files):
                data=panels[name]
                if data.ndim!=1 or len(data)<a.context*a.windows:raise ValueError('short or invalid panel '+name)
                for i in range(a.windows):
                    key=f'{name}:{i}'
                    if key in state['items']:continue
                    if time.monotonic()>=end or (work/'STOP').exists() or (a.stop_file and Path(a.stop_file).exists()):raise InterruptedError('deadline or STOP')
                    ids=torch.from_numpy(np.array(data[i*a.context:(i+1)*a.context],dtype=np.int64)[None]).to(a.device)
                    teacher_ids=ids.cpu().to(teacher_device) if teacher_device!=a.device else ids
                    th=teacher.model(input_ids=teacher_ids,use_cache=False).last_hidden_state
                    if a.device.startswith('xla'):
                        th=th.cpu()
                    sh=student.hidden(ids)
                    if a.device.startswith('xla'):
                        sh=sh.cpu()
                        # The two vocabulary heads and KL are evaluated on host RAM.
                        student_head=student.qwen.embed_tokens.weight.cpu()
                        teacher_head=teacher.get_output_embeddings().weight.cpu()
                        metric_ids=ids.cpu()
                    else:
                        student_head=student.qwen.embed_tokens.weight
                        teacher_head=teacher.get_output_embeddings().weight
                        metric_ids=ids
                    result=ce_kl(sh,th,student_head,teacher_head,metric_ids,tile=a.tile)
                    teacher_result=ce_kl(th,th,teacher_head,teacher_head,metric_ids,tile=a.tile)
                    state['items'][key]=dict(panel=name,window=i,student=result,teacher=teacher_result)
                    publish()
            from extent.quality_benchmark_156 import encode_pair
            from extent.eval180_choices import score_continuation, result as choice_result
            for job in jobs:
                key='choice:'+job['id']
                if key in state['items']:continue
                if time.monotonic()>=end or (work/'STOP').exists() or (a.stop_file and Path(a.stop_file).exists()):raise InterruptedError('deadline or STOP')
                scores={'teacher':[],'student':[]}; lengths=[]; truncations=[]
                for context,continuation in job['pairs']:
                    ids,start=encode_pair(tokenizer,context,continuation)
                    if len(ids)-start>=a.context:raise ValueError('choice longer than context')
                    removed=max(0,len(ids)-a.context);ids=ids[removed:];start-=removed
                    size=len(ids)
                    if a.device.startswith('xla'):
                        padded=min(a.context, 1 << (size-1).bit_length())
                        ids=ids+[tokenizer.eos_token_id]*(padded-size)
                    tensor=torch.tensor([ids],dtype=torch.long,device=a.device)
                    teacher_tensor=tensor.cpu().to(teacher_device) if teacher_device!=a.device else tensor
                    th=teacher.model(input_ids=teacher_tensor,use_cache=False).last_hidden_state;sh=student.hidden(tensor)
                    scores['teacher'].append(score_continuation(th[:,:size],teacher.get_output_embeddings().weight,teacher_tensor[:,:size],start,a.tile))
                    scores['student'].append(score_continuation(sh[:,:size],student.qwen.embed_tokens.weight,tensor[:,:size],start,a.tile))
                    lengths.append(size-start);truncations.append(removed)
                state['items'][key]=dict(kind='choice',task=job['task'],subject=job.get('subject',''),truncated_context_tokens=truncations,
                    teacher=choice_result(scores['teacher'],job['norms'],job['gold']),student=choice_result(scores['student'],job['norms'],job['gold']))
                publish()
        state['status']='completed'
    except InterruptedError:state['status']='partial'
    except Exception as exc:
        state.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:1000]);raise
    finally:
        state['summary']={}
        for name in panels.files:
            items=[r for r in state['items'].values() if r.get('panel')==name]
            if items:state['summary'][name]=dict(windows=len(items),student=summarize([r['student'] for r in items]),teacher=summarize([r['teacher'] for r in items]))
        state['tasks']={}
        for task in sorted({r['task'] for r in state['items'].values() if r.get('kind')=='choice'}):
            rows=[r for r in state['items'].values() if r.get('kind')=='choice' and r['task']==task]
            state['tasks'][task]=dict(n=len(rows),**{role:dict(acc=sum(r[role]['acc'] for r in rows)/len(rows),acc_norm=sum(r[role]['acc_norm'] for r in rows)/len(rows)) for role in ('teacher','student')})
        publish()


if __name__=='__main__':main()
