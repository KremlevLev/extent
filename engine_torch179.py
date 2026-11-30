"""Bounded FP32 chunked versus FP64 sequential recurrence study.

Experiments use disposable branches and never overwrite source model weights.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

SOURCE_SHA = 'd62339838b407ffbc332e4d96df699aa7810a980110df3b84631359945acc71b'
SOURCE_PREFIX = 'experiments/exp176-paired-precision-v1/fp32'
ORIGIN = 124878848


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def notify(message):
    try:
        from extent.notifications import send_telegram_message
        send_telegram_message('Extent EXP179: ' + message)
    except Exception as exc:
        print('telegram_error', type(exc).__name__, flush=True)


def upload_and_verify(work, root, policy):
    """Upload immutable report bytes, then read the exact commit and compare SHA."""
    from huggingface_hub import HfApi, hf_hub_download
    repo = os.environ.get('EXTENT_HF_CHECKPOINT_REPO', 'levkremlev888/extent')
    run_id = hashlib.sha256(str(work).encode()).hexdigest()[:20]
    name = 'experiments/exp179-recurrence-v1/' + run_id + '/summary.json'
    source = work / 'exp179-summary.json'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    api = HfApi(token=os.environ.get('HF_TOKEN'))
    commit = policy.call(api.upload_file, path_or_fileobj=str(source), path_in_repo=name,
                         repo_id=repo, repo_type='dataset', commit_message='EXP179 recurrence diagnostics')
    downloaded = policy.call(hf_hub_download, repo_id=repo, repo_type='dataset', filename=name,
                             revision=commit.oid, token=os.environ.get('HF_TOKEN'),
                             local_dir=str(root/'report-verification'), force_download=True)
    if hashlib.sha256(Path(downloaded).read_bytes()).hexdigest() != digest:
        raise ValueError('Remote report SHA mismatch')
    return dict(file=name, commit=commit.oid, sha256=digest)


def worker(args):
    import types
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch.utils.checkpoint import checkpoint
    from extent.torch_continue_176 import FullStudent, TrainingMamba, load_config, save_current
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'results' / 'EXP-176-diagnostic-code'))
    from sequential_oracle import sequential_oracle

    root, out = Path(args.root), Path(args.work_dir)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    budget = min(int(args.memory_gib * 2**30), free - 5 * 2**30)
    if budget < 40 * 2**30:
        raise RuntimeError('Insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(budget / total)
    saved = torch.load(root / 'source' / 'CURRENT.pt', map_location='cpu', mmap=True, weights_only=True)
    if saved['step'] != 2502 or saved['cursor'] != ORIGIN:
        raise ValueError('Unexpected source step or cursor')
    model = FullStudent(load_config(root / 'teacher'), backend='chunked')
    model.load_state_dict(saved['model'], strict=True, assign=True)
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, betas=(.9, .95), eps=1e-8, weight_decay=0., fused=True)
    for group in saved['optimizer']['param_groups']:
        group.update(fused=True, foreach=False)
    optimizer.load_state_dict(saved['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = 1e-6
    source_contract = saved['contract']
    del saved

    original = TrainingMamba.forward
    def forward(self, u, **kwargs):
        if self.backend != 'oracle64':
            return original(self, u, **kwargs)
        return F.linear(sequential_oracle(*self.components(u), self, dtype=torch.float64).flatten(-2), self.out_weight)
    TrainingMamba.forward = forward
    def hidden(self, tokens):
        h = self.qwen.embed_tokens(tokens)
        pos = torch.arange(tokens.shape[1], device=tokens.device)[None]
        rope = self.qwen.rotary_emb(h, pos)
        for i, layer in enumerate(self.qwen.layers):
            mixer = None if i in self.retained else self.mixers[str(i)]
            inputs = (h, layer, mixer, pos, rope)
            h = checkpoint(self.block, *inputs, use_reentrant=False) if self.checkpoint_blocks and torch.is_grad_enabled() else self.block(*inputs)
        return self.qwen.norm(h)
    model.hidden = types.MethodType(hidden, model)
    for mixer in model.mixers.values():
        mixer.backend = args.arm

    tr = np.memmap(Path(args.corpus) / 'train.bin', dtype='<i4', mode='r')
    va = np.memmap(Path(args.corpus) / 'validation.bin', dtype='<i4', mode='r')
    c4 = np.memmap(Path(args.c4) / 'validation.bin', dtype='<i4', mode='r')
    if ORIGIN + (args.windows + args.steps) * args.length > len(tr):
        raise ValueError('Not enough fresh corpus')
    def tokens(array, offset):
        return torch.from_numpy(np.array(array[offset:offset + args.length], dtype=np.int64)[None]).cuda()
    def evaluate(array):
        model.eval()
        with torch.no_grad():
            return sum(float(model(tokens(array, i * args.length))) for i in range(args.validation_windows)) / args.validation_windows
    report = dict(arm=args.arm, status='running', source_sha=SOURCE_SHA, source_step=2502,
                  length=args.length, effective_batch=1, diagnostic=[], training=[], validation=[])
    path = out / ('exp179-' + args.arm + '.json')
    write(path, report)
    def save_progress():
        from extent.weekend_storage_176 import check_ram_growth, host_available, disk_guard
        disk_guard(out, 30)
        check_ram_growth(root, 120)
        if host_available() < 55 * 2**30 or shutil.disk_usage(root).free < 30 * 2**30:
            raise MemoryError('Insufficient RAM for atomic checkpoint; prior state retained')
        branch = root / args.arm
        branch.mkdir(exist_ok=True)
        contract = dict(source_contract, exp179_arm=args.arm, exp179_length=args.length,
                        exp179_diagnostic_windows=args.windows, exp179_effective_batch=1)
        steps = len(report['training'])
        save_current(branch, dict(version=1, contract=contract, step=2502+steps,
                     cursor=ORIGIN+(args.windows+steps)*args.length,
                     model=model.state_dict(), optimizer=optimizer.state_dict()))
        report['saved_step'] = 2502+steps
        report['saved_cursor'] = ORIGIN+(args.windows+steps)*args.length
        write(path, report)
    try:
        for i in range(args.windows):
            if time.time() >= args.deadline or (out / 'STOP').exists():
                break
            at = ORIGIN + i * args.length
            model.train(); model.zero_grad(set_to_none=True)
            loss = model(tokens(tr, at)); loss.backward(); torch.cuda.synchronize()
            groups = {}
            gradient_path = root / ('gradient-' + str(i) + '.pt')
            reference = None
            if args.arm == 'oracle64' and gradient_path.exists():
                reference = torch.load(gradient_path, map_location='cpu', mmap=True, weights_only=True)
            gradients = {} if args.arm == 'chunked' else None
            comparison = {}
            for name, param in model.named_parameters():
                if param.grad is not None:
                    parts = name.split('.')
                    group = '.'.join(parts[:3] if parts[:2] == ['qwen', 'layers'] else parts[:2])
                    value = float(param.grad.detach().double().square().sum())
                    groups[group] = groups.get(group, 0.) + value
                    if gradients is not None:
                        gradients[name] = param.grad.detach().cpu().clone()
                    if reference is not None and name in reference:
                        current = param.grad.detach().double()
                        ref = reference[name].to(device=current.device, dtype=torch.float64)
                        row = comparison.setdefault(group, [0., 0., 0., 0.])
                        row[0] += float((current * ref).sum())
                        row[1] += float(current.square().sum())
                        row[2] += float(ref.square().sum())
                        row[3] += float((current-ref).square().sum())
            if gradients is not None:
                torch.save(gradients, gradient_path)
                del gradients
            comparisons = {k: dict(cosine=d/math.sqrt(a*b) if a*b else None,
                                   relative_l2=math.sqrt(e/b) if b else None)
                           for k,(d,a,b,e) in comparison.items()}
            report['diagnostic'].append(dict(offset=at, loss=float(loss.detach()), group_norms={k: math.sqrt(v) for k,v in groups.items()}, comparison_to_chunked=comparisons))
            write(path, report)
            print('DIAGNOSTIC', args.arm, i, float(loss), flush=True)
        report['validation'].append(dict(step=0, edu=evaluate(va), c4=evaluate(c4)))
        last_save = time.monotonic()
        for i in range(args.steps):
            if time.time() >= args.deadline or (out / 'STOP').exists():
                break
            at = ORIGIN + (args.windows + i) * args.length
            model.train(); optimizer.zero_grad(set_to_none=True)
            loss = model(tokens(tr, at)); loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            optimizer.step(); torch.cuda.synchronize()
            report['training'].append(dict(step=i+1, offset=at, loss=float(loss.detach()), gradient_norm=norm))
            write(path, report)
            print('UPDATE', args.arm, i+1, float(loss), flush=True)
            if (i+1) % 128 == 0 and time.time() < args.deadline - 300:
                report['validation'].append(dict(step=i+1, edu=evaluate(va), c4=evaluate(c4)))
                write(path, report)
                notify(args.arm + ' progress; updates=' + str(i+1))
            if time.monotonic() - last_save >= 3600 and time.time() < args.deadline - 300:
                save_progress(); last_save = time.monotonic()
        report['validation'].append(dict(step=len(report['training']), edu=evaluate(va), c4=evaluate(c4)))
        report['status'] = 'completed' if len(report['diagnostic']) == args.windows and len(report['training']) == args.steps else 'partial'
        if report['training']:
            save_progress()
    except Exception as exc:
        report.update(status='failed', error=type(exc).__name__, traceback=traceback.format_exc())
        raise
    finally:
        write(path, report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work-dir', required=True); p.add_argument('--corpus', required=True); p.add_argument('--c4', required=True)
    p.add_argument('--until', required=True); p.add_argument('--length', type=int, default=128)
    p.add_argument('--windows', type=int, default=3); p.add_argument('--steps', type=int, default=4)
    p.add_argument('--validation-windows', type=int, default=16); p.add_argument('--memory-gib', type=float, default=85)
    p.add_argument('--root'); p.add_argument('--arm', choices=['chunked', 'oracle64']); p.add_argument('--deadline', type=float)
    a = p.parse_args()
    if a.arm:
        return worker(a)
    from filelock import FileLock
    from huggingface_hub import hf_hub_download
    from extent.weekend_storage_176 import create_ram_workspace, disk_guard
    from extent.hf_download_retry import DownloadPolicy
    from extent.broad_corpus import digest_file, PackedCorpus
    from engine_torch170 import restore_remote
    end = datetime.fromisoformat(a.until)
    if end.tzinfo is None or end.timestamp() - time.time() < 3600:
        raise ValueError('Timezone-aware deadline at least one hour away required')
    if min(a.length, a.windows, a.steps, a.validation_windows) < 1:
        raise ValueError('All dimensions must be positive')
    work = Path(a.work_dir).resolve(); work.mkdir(parents=True, exist_ok=True)
    if not all(os.environ.get(x) for x in ('HF_TOKEN', 'TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID')):
        raise ValueError('HF and Telegram credentials required')
    with FileLock(str(work / 'server.lock'), timeout=0):
        if (work / 'STOP').exists():
            raise ValueError('STOP exists; clear explicitly')
        disk_guard(work, 30)
        root = create_ram_workspace(work)
        os.environ.update(HF_HOME=str(root/'hf-cache'), HF_XET_CACHE=str(root/'xet'), TMPDIR=str(root/'tmp'), USE_TORCH='1', USE_TF='0', USE_FLAX='0')
        (root/'tmp').mkdir(exist_ok=True)
        deadline = end.timestamp() - 25 * 60
        notify('started; bounded recurrence comparison')
        summary = dict(status='preparing', source_sha=SOURCE_SHA, arms={}, deadline=a.until,
                       runner_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       caveat='short-context updates, batch1; validation windows truncated; different from 1024-token training')
        write(work/'exp179-summary.json', summary)
        try:
            from extent.status_autostart import ensure_listener
            ensure_listener(work, 'exp179-summary.json')
        except Exception as exc:
            print('status_bot_error', type(exc).__name__, flush=True)
        try:
            source = root/'source'; source.mkdir(exist_ok=True)
            if not (source/'CURRENT.pt').exists():
                restore_remote(source, DownloadPolicy(root/'transport', deadline=deadline), prefix=SOURCE_PREFIX)
            if digest_file(source/'CURRENT.pt') != SOURCE_SHA:
                raise ValueError('Source SHA mismatch')
            expected=json.loads((Path(__file__).parent/'results/EXP-176-source-reference.json').read_text())
            if PackedCorpus(a.corpus).identity != expected['corpus_identity']:
                raise ValueError('Corpus identity mismatch')
            PackedCorpus(a.c4)
            hf_hub_download(repo_id='Qwen/Qwen3-1.7B-Base', filename='config.json', revision='ea980cb0a6c2ae4b936e82123acc929f1cec04c1', local_dir=str(root/'teacher'), token=os.environ.get('HF_TOKEN'))
            for index, arm in enumerate(('chunked','oracle64')):
                remaining = deadline - time.time()
                if remaining < 60 or (work/'STOP').exists(): break
                arm_end = time.time() + remaining / (2 - index)
                arm_deadline = arm_end - 25 * 60
                if arm_deadline <= time.time(): break
                cmd = [sys.executable, '-u', '-m', 'engine_torch179', '--work-dir', str(work), '--corpus', a.corpus, '--c4', a.c4, '--until', a.until, '--root', str(root), '--arm', arm, '--deadline', str(arm_deadline), '--length', str(a.length), '--windows', str(a.windows), '--steps', str(a.steps), '--validation-windows', str(a.validation_windows), '--memory-gib', str(a.memory_gib)]
                try:
                    proc = subprocess.run(cmd, timeout=max(1, arm_end-time.time()), check=False)
                    summary['arms'][arm] = dict(returncode=proc.returncode)
                except subprocess.TimeoutExpired:
                    summary['arms'][arm] = dict(status='timed_out')
                path = work/('exp179-'+arm+'.json')
                if path.exists(): summary['arms'][arm]['report'] = json.loads(path.read_text())
                branch = root/arm
                if (branch/'CURRENT.pt').exists() and path.exists():
                    try:
                        from engine_torch170 import sync_remote
                        prefix = 'experiments/exp179-recurrence-v1/' + hashlib.sha256(str(work).encode()).hexdigest()[:20] + '/' + arm
                        remote = sync_remote(branch, path, DownloadPolicy(root/'transport', deadline=end.timestamp()-30), prefix=prefix, remove_local=False, checkpoint_step=summary['arms'][arm]['report']['saved_step'])
                        summary['arms'][arm]['remote'] = remote
                        notify(arm+' checkpoint verified; step='+str(remote['step']))
                    except Exception as exc:
                        summary['arms'][arm]['sync_error'] = type(exc).__name__
                        notify(arm+' checkpoint upload failed; RAM retained')
                write(work/'exp179-summary.json', summary)
            summary['status'] = 'completed' if all(summary['arms'].get(x,{}).get('report',{}).get('status') == 'completed' for x in ('chunked','oracle64')) else 'partial'
            write(work/'exp179-summary.json', summary)
            try:
                remote = upload_and_verify(work, root, DownloadPolicy(root/'transport', deadline=end.timestamp()-30))
                write(work/'exp179-upload.json', remote)
                from extent.weekend_storage_176 import verify_owned
                owned = verify_owned(root)
                for arm, item in summary['arms'].items():
                    state = owned / arm / 'CURRENT.pt'
                    if state.exists() and (not item.get('remote') or digest_file(state) != item['remote']['sha256']):
                        raise ValueError('Unverified checkpoint prevents cleanup')
                if any(p.is_symlink() for p in owned.rglob('*')):
                    raise ValueError('Symlink prevents cleanup')
                shutil.rmtree(owned)
                (work/'ram-workspace.json').unlink(missing_ok=True)
                write(work/'exp179-cleanup.json', dict(status='verified_and_removed', report=remote))
                notify(summary['status'] + '; report verified on HF; RAM cleaned')
            except Exception as exc:
                write(work/'exp179-cleanup.json', dict(status='retained', error=type(exc).__name__))
                notify(summary['status'] + '; upload or cleanup failed; RAM retained')
        except BaseException as exc:
            summary.update(status='failed', error=type(exc).__name__, traceback=traceback.format_exc())
            write(work/'exp179-summary.json', summary); notify('failed; RAM retained; '+type(exc).__name__)
            raise


if __name__ == '__main__':
    main()
