"""CUDA integration regression for a previously trained DoRA checkpoint.

Run twice in separate processes: ``save`` then ``reload``.  This is a
checkpoint-only test and never invokes a trainer or optimizer.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from swift.tuners import Swift


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('save', 'reload'))
    parser.add_argument('--base', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--load-adapter', help='adapter directory to load; defaults to the source checkpoint')
    parser.add_argument('--output', required=True)
    parser.add_argument('--record', required=True)
    args = parser.parse_args()

    base, checkpoint, output = map(Path, (args.base, args.checkpoint, args.output))
    load_adapter = Path(args.load_adapter) if args.load_adapter else checkpoint
    record_path = Path(args.record)
    assert torch.cuda.is_available(), 'CUDA runtime unavailable'
    torch.cuda.set_device(0)
    config = json.loads((checkpoint / 'adapter_config.json').read_text())
    training_state = json.loads((checkpoint / 'trainer_state.json').read_text())
    load_config = json.loads((load_adapter / 'adapter_config.json').read_text())
    assert config['use_dora'] is True
    assert config['lora_dropout'] == 0.0
    assert config['r'] == 8 and config['lora_alpha'] == 16
    assert training_state['global_step'] == 8, training_state.get('global_step')
    assert load_config['use_dora'] is True
    assert load_config['lora_dropout'] == 0.0
    assert load_config['r'] == 8 and load_config['lora_alpha'] == 16
    assert config['target_modules'] == ['v_proj', 'q_proj'] or config['target_modules'] == ['q_proj', 'v_proj']

    jt = None
    if os.environ.get('MS_SWIFT_DELIVERY_RUNTIME') == 'jittor':
        import jittor as jt
        scope = jt.runtime.scope(use_cuda=1, backend_fallback='error')
    else:
        from contextlib import nullcontext
        scope = nullcontext()

    with scope:
        before = int(jt.core.backend_fallback_count()) if jt else None
        tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True)
        model = model.to('cuda:0').eval()
        model = Swift.from_pretrained(model, str(load_adapter), is_trainable=False)
        model.eval()

        param_devices = sorted({str(p.device) for p in model.parameters()})
        assert param_devices == ['cuda:0'], param_devices
        ids = tokenizer('A fixed local DoRA checkpoint reload probe.', return_tensors='pt').input_ids.to('cuda:0')
        with torch.no_grad():
            logits = model(input_ids=ids).logits.detach().float().cpu()
        assert torch.isfinite(logits).all()

        if args.phase == 'save':
            assert not output.exists(), f'refusing to overwrite {output}'
            output.mkdir(parents=True)
            model.save_pretrained(str(output), safe_serialization=True)
            state_hash = digest(output / 'adapter_model.safetensors')
            torch.save({'input_ids': ids.cpu(), 'logits': logits}, output / 'cuda-probe.pt')
            record = {
                'phase': 'save', 'device': 'cuda:0', 'model_devices': param_devices,
                'base_dir': str(base), 'checkpoint_dir': str(checkpoint), 'saved_dir': str(output),
                'loaded_adapter_dir': str(load_adapter),
                'checkpoint_adapter_sha256': digest(checkpoint / 'adapter_model.safetensors'),
                'loaded_adapter_sha256': digest(load_adapter / 'adapter_model.safetensors'),
                'saved_adapter_sha256': state_hash, 'config': config,
                'source_training_job': '151460', 'checkpoint_global_step': training_state['global_step'],
                'logits_shape': list(logits.shape), 'fallback_before': before,
                'python_torch_version': torch.__version__, 'cuda_device': torch.cuda.get_device_name(0),
            }
        else:
            saved_probe = torch.load(output / 'cuda-probe.pt', map_location='cpu', weights_only=True)
            assert torch.equal(ids.cpu(), saved_probe['input_ids']), 'tokenizer/input mismatch across processes'
            max_error = float((logits - saved_probe['logits']).abs().max())
            assert torch.allclose(logits, saved_probe['logits'], atol=1e-6, rtol=1e-6), max_error
            record = {
                'phase': 'reload', 'device': 'cuda:0', 'model_devices': param_devices,
                'reloaded_dir': str(load_adapter), 'reloaded_adapter_sha256': digest(load_adapter / 'adapter_model.safetensors'),
                'source_training_job': '151460', 'checkpoint_global_step': training_state['global_step'],
                'logits_shape': list(logits.shape), 'max_abs_logit_error': max_error,
                'fallback_before': before, 'python_torch_version': torch.__version__,
                'cuda_device': torch.cuda.get_device_name(0),
            }
        if jt:
            record['fallback_after'] = int(jt.core.backend_fallback_count())
            assert record['fallback_after'] == before, record
            record['framework_version'] = importlib.metadata.version('jittor')
            record['compat_version'] = importlib.metadata.version('jittor-compat')
            record['integration_version'] = importlib.metadata.version('jittor-ms-swift')
            for distribution in ('jittor', 'jittor-compat'):
                direct = importlib.metadata.distribution(distribution).read_text('direct_url.json')
                identity = json.loads(direct) if direct else {}
                record[distribution.replace('-', '_') + '_commit'] = identity.get('vcs_info', {}).get('commit_id')
        record['ms_swift_version'] = importlib.metadata.version('ms-swift')
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
