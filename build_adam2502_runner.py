"""Build the step2502 comparison from the existing TPU campaign code."""
from pathlib import Path

root = Path(__file__).resolve().parent
worker = (root/'engine_tpu175.py').read_text(encoding='utf-8')
worker = worker.replace('engine_tpu175', 'engine_tpu_adam2502')
worker = worker.replace('SOURCE_CURSOR = 83_886_080', 'SOURCE_CURSOR = 124_878_848')
worker = worker.replace('ARMS = ("ce", "kl", "mixed")', 'ARMS = ("saved", "reset")')
worker = worker.replace('    report_path = Path(args.report)', '    WEIGHTS = {"saved": (1., 0.), "reset": (1., 0.)}\n    report_path = Path(args.report)')
needle = '''    devices = jax.devices("tpu")'''
addition = '''    # Import the exact pinned PyTorch source on CPU, before touching TPU state.
    import torch
    from extent.torch_continue_176 import FullStudent, load_config, destinations
    from torch_to_jax_checkpoint import convert_checkpoint
    source = root / 'source2502' / 'CURRENT.pt'
    expected_sha = 'd62339838b407ffbc332e4d96df699aa7810a980110df3b84631359945acc71b'
    if digest_file(source) != expected_sha:
        raise ValueError('Source checkpoint SHA mismatch')
    saved = torch.load(source, map_location='cpu', mmap=True, weights_only=True)
    model = FullStudent(load_config(root / 'qwen'), backend='chunked')
    template = dict(mamba=bank, qwen=jax.tree.map(lambda x: x.astype(np.float32), (layers, last, embedding, norm)))
    import optax
    from collections import namedtuple
    placeholder = (None, optax.ScaleByAdamState(count=np.asarray(0, np.int32), mu=template, nu=template))
    template, converted_state, source_cursor = convert_checkpoint(saved, model, template, placeholder, destinations)
    if source_cursor != SOURCE_CURSOR:
        raise ValueError('Source cursor mismatch')
    del saved, model
    devices = jax.devices("tpu")'''
if worker.count(needle) != 1:raise RuntimeError('worker template changed')
worker=worker.replace(needle,addition)
old='''    parameters = jax.device_put(dict(
        mamba=bank, qwen=jax.tree.map(lambda x: x.astype(np.float32), (layers, last, embedding, norm)),
    ), parameter_layout)
    tx = optimizer()
    state = tx.init(parameters)'''
new='''    parameters = jax.device_put(template, parameter_layout)
    tx = optimizer()
    state = tx.init(parameters)
    if args.arm == 'saved':
        state = (state[0], converted_state[1])'''
if worker.count(old)!=1:raise RuntimeError('parameter template changed')
worker=worker.replace(old,new)
worker=worker.replace('source_step=5120, source_cursor=SOURCE_CURSOR','source_step=2502, source_cursor=SOURCE_CURSOR')
worker=worker.replace('optimizer="fresh Adam(.9,.95), clip1"','optimizer=args.arm + " Adam(.9,.95), clip1"')
worker=worker.replace('warmup_updates=32','warmup_updates=0')
worker=worker.replace('abs(monitor - 2.58102) > .08','abs(initial["ce"] - 2.537057) > .08')
worker=worker.replace('Frozen EXP171 replay mismatch','Source step2502 replay mismatch')
worker=worker.replace('rate = 1e-6 * min(1., (step + 1) / 32)','rate = 1e-6')
(root/'engine_tpu_adam2502.py').write_text(worker,encoding='utf-8')

supervisor=(root/'engine_tpu_campaign.py').read_text(encoding='utf-8')
supervisor=supervisor.replace('This runner uses the EXP171 JAX source fixed by engine_tpu175.prepare.\nIt does not load PyTorch checkpoints or compare saved versus reset Adam.', 'Compares preserved and reset Adam from the verified EXP176 step2502 source.')
supervisor=supervisor.replace('engine_tpu175', 'engine_tpu_adam2502')
supervisor=supervisor.replace("('ce', 'kl', 'mixed')", "('saved', 'reset')")
supervisor=supervisor.replace("source='EXP171 CURRENT5120'", "source='EXP176 FP32 step2502'")
supervisor=supervisor.replace("optimizer='fresh Adam'", "optimizer='saved vs reset Adam'")
needle="            os.environ.update(environment(root, 'tpu,cpu'))"
addition="""            # Download directly to owned RAM, preserving checkpoint SHA.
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
            os.environ.update(environment(root, 'tpu,cpu'))"""
if supervisor.count(needle)!=1:raise RuntimeError('supervisor template changed')
supervisor=supervisor.replace(needle,addition)
supervisor=supervisor.replace("os.environ.update(environment(root, 'tpu,cpu'))", "os.environ.update(environment(root, 'tpu,cpu'))\n            os.environ['USE_TORCH'] = '1'")
(root/'engine_tpu_adam2502_campaign.py').write_text(supervisor,encoding='utf-8')
