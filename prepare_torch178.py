"""Generate the paired full-vs-Mamba CE runner from the validated EXP177 runner."""
from pathlib import Path

source = Path(__file__).with_name('engine_torch177.py').read_text(encoding='utf-8')
source = source.replace('EXP177', 'EXP178').replace('exp177', 'exp178').replace('engine_torch177', 'engine_torch178')
source = source.replace("PREFIX='experiments/exp178-ce-kd-v1'", "PREFIX='experiments/exp178-full-mamba-ce-v1'")
source = source.replace("'kd'", "'mamba'").replace('KD', 'MAMBA')
old = "    for group in optimizer.param_groups:group['lr']=1e-6\n    teacher="
new = """    for group in optimizer.param_groups:group['lr']=1e-6
    if args.arm=='mamba':
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith('mixers.'))
        trainable=[name for name,param in model.named_parameters() if param.requires_grad]
        frozen=[name for name,param in model.named_parameters() if not param.requires_grad]
        if not trainable or not frozen or any(not name.startswith('mixers.') for name in trainable):
            raise ValueError('Mamba-only parameter selection failed')
        print('MAMBA_ONLY trainable_tensors=',len(trainable),'frozen_tensors=',len(frozen),flush=True)
    teacher="""
assert source.count(old) == 1
source = source.replace(old,new)
old = """            if args.arm=='ce':ce=model(tokens);kl=ce.detach().new_zeros(())
            else:ce,kl=distillation_microbatch(model,teacher,tokens,tile=args.tile)
            objective=ce if args.arm=='ce' else .5*(ce+kl)"""
new = """            ce=model(tokens);kl=ce.detach().new_zeros(())
            objective=ce"""
assert source.count(old) == 1
source=source.replace(old,new).replace("teacher_training_inputs=u*INPUTS if args.arm=='mamba' else 0", "teacher_training_inputs=0").replace("teacher_training_inputs=(step-2502)*INPUTS if args.arm=='mamba' else 0", "teacher_training_inputs=0")
source=source.replace("experiment=177", "experiment=178").replace("'torch-full-ce-v1'", "'torch-ce-full-vs-mamba-v1'")
Path(__file__).with_name('engine_torch178.py').write_text(source,encoding='utf-8')
