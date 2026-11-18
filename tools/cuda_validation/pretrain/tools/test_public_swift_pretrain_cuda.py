"""Strict adapted CUDA node for the public Swift `swift pt`/pretrain_main route."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def _manifest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()}


def test_public_swift_pretrain_fp16_default_scaler_cuda_checkpoint_reload():
    from swift import PretrainArguments, pretrain_main

    root = Path(os.environ['T04_PRETRAIN_TASK'])
    model = Path(os.environ['T04_PRETRAIN_MODEL'])
    data = Path(os.environ['T04_PRETRAIN_DATA'])
    out = Path(os.environ['T04_PRETRAIN_OUTPUT'])
    trace = Path(os.environ['T04_PRETRAIN_TRACE'])
    args = PretrainArguments(
        model=str(model), model_type='qwen2', template='qwen', dataset=[str(data)],
        use_chat_template=False, loss_scale='all', use_logits_to_keep=False, tuner_type='lora',
        torch_dtype='float32', fp16=True, bf16=False, attn_impl='eager',
        max_steps=8, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_length=128, learning_rate=1e-3, weight_decay=0.0, max_grad_norm=1.0,
        save_steps=8, save_total_limit=1, save_only_model=True, logging_steps=1,
        report_to=[], dataloader_num_workers=0, dataset_num_proc=1,
        split_dataset_ratio=0.0, seed=20261109, output_dir=str(out),
        external_plugins=[str(root / 'tools/pretrain_audit_callback.py')],
        callbacks=['t04_strict_pretrain_fp16_scaler_audit'])
    assert args.loss_scale == 'all' and args.use_chat_template is False
    assert args.use_logits_to_keep is False, 'public pretrain logits optimization must be disabled'
    assert args.fp16 is True and args.bf16 is False and str(args.torch_dtype).endswith('float32')
    import jittor as jt
    from jittor._runtime.fallback import forbid_backend_fallbacks
    fallback_before = int(jt.core.backend_fallback_count())
    with jt.runtime.scope(use_cuda=1, backend_fallback='error'), forbid_backend_fallbacks():
        result = pretrain_main(args)
    fallback_after = int(jt.core.backend_fallback_count())
    assert fallback_before == 0 and fallback_after == fallback_before
    assert hashlib.sha256(Path(os.environ['T04_PRETRAIN_EXPECTED_CORE']).read_bytes()).hexdigest() == os.environ['T04_PRETRAIN_CORE_SHA256']
    ckpt = Path(result['last_model_checkpoint'])
    assert ckpt.is_dir(), f'missing Swift checkpoint: {ckpt}'
    assert int(result.get('global_step', -1)) == 8, result
    assert (ckpt / 'adapter_config.json').is_file()
    assert any(p.suffix == '.safetensors' for p in ckpt.rglob('*') if p.is_file())
    callback_rows = [json.loads(x) for x in trace.read_text().splitlines() if x.strip()]
    assert sum(x['event'] == 'optimizer_step' for x in callback_rows) == 8
    assert sum(x['event'] == 'clip_boundary' for x in callback_rows) == 8
    skips = [x for x in callback_rows if x['event'] == 'optimizer_step' and x['skipped']]
    updates = [x for x in callback_rows if x['event'] == 'optimizer_step' and not x['skipped']]
    assert skips and updates and max(x['index'] for x in skips) < min(x['index'] for x in updates)
    assert any(x['event'] == 'pre_optimizer' and x['overflow_cleared'] for x in callback_rows)
    assert all(x['lora_tensors_changed'] == 0 and x['scale_after'] < x['scale_before'] for x in skips)
    assert all(x['lora_tensors_changed'] > 0 for x in updates)
    assert any(x['event'] == 'train_end' and x['optimizer_updates'] == len(updates)
               and x['overflow_skips'] == len(skips) for x in callback_rows)
    losses = [x['loss'] for x in callback_rows if x['event'] == 'loss']
    assert losses and all(float('-inf') < x < float('inf') for x in losses)
    assert any(x != 0.0 for x in losses)
    checkpoint_before = _manifest(ckpt)
    assert checkpoint_before

    env = os.environ.copy()
    env['T04_PRETRAIN_RELOAD_CHECKPOINT'] = str(ckpt)
    env['T04_PRETRAIN_RELOAD_RECEIPT'] = str(out / 'fresh-reload.json')
    env['T04_PRETRAIN_RELOAD_RESULT'] = str(out / 'fresh-reload.jsonl')
    completed = subprocess.run([sys.executable, str(root / 'tools/reload_pretrain_cuda.py')],
                               env=env, cwd=str(root), capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stdout + '\n' + completed.stderr
    reload_receipt = json.loads(Path(env['T04_PRETRAIN_RELOAD_RECEIPT']).read_text())
    assert reload_receipt['response'].strip()
    assert reload_receipt['fallback_delta'] == 0
    assert reload_receipt['loaded_core_sha256'] == os.environ['T04_PRETRAIN_CORE_SHA256']
    assert _manifest(ckpt) == checkpoint_before, 'checkpoint changed during fresh CUDA reload'
