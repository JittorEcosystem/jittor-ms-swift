"""Strict adapted CUDA acceptance for Swift's public GKD trainer."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import gc
import numbers

import numpy as np
import pytest

from gkd_audit_callback import StrictGkdCallback


def _env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f'missing frozen input {name}')
    return value


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _trace(path, stage, **payload):
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps({'stage': stage, **payload}, sort_keys=True, default=str) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _flatten_response_token_ids(samples):
    """Accept Swift's flat single-turn or nested multi-turn integer ID shape."""
    ids = []
    for sample in samples:
        value = sample.response_token_ids
        if not isinstance(value, (list, tuple)):
            raise AssertionError('response_token_ids must be a sequence')
        if all(isinstance(token, numbers.Integral) and not isinstance(token, bool) for token in value):
            ids.extend(int(token) for token in value)
            continue
        for sequence in value:
            if not isinstance(sequence, (list, tuple)) or not all(
                    isinstance(token, numbers.Integral) and not isinstance(token, bool) for token in sequence):
                raise AssertionError('response_token_ids contains a non-integer or mixed-shape value')
            ids.extend(int(token) for token in sequence)
    return ids


@pytest.mark.cuda
def test_public_swift_gkd_full_vocab_and_topk_cuda(tmp_path, monkeypatch):
    student = Path(_env('T04_GKD_STUDENT')).resolve()
    teacher = Path(_env('T04_GKD_TEACHER')).resolve()
    dataset = Path(_env('T04_GKD_DATASET')).resolve()
    root_output = Path(_env('T04_GKD_OUTPUT')).resolve()
    trace = Path(_env('T04_GKD_TRACE')).resolve()
    core = Path(_env('T04_GKD_EXPECTED_CORE')).resolve()
    assert student.is_dir() and teacher.is_dir() and student != teacher
    assert dataset.is_file() and not root_output.exists() and not trace.exists()
    assert _sha(student / 'model.safetensors') == _env('T04_GKD_STUDENT_WEIGHTS_SHA256')
    assert _sha(teacher / 'model.safetensors') == _env('T04_GKD_TEACHER_WEIGHTS_SHA256')
    assert _sha(dataset) == _env('T04_GKD_DATASET_SHA256')
    rows = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    assert len(rows) == 4 and all(row.get('messages') and row.get('solution') for row in rows)
    assert os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('MODELSCOPE_OFFLINE') == '1'
    # Only IDs shared by the student's vocabulary and the teacher's tokenizer may
    # flow through the public GKD teacher forward (teacher-only multimodal IDs excluded).
    student_tok = json.loads((student / 'tokenizer.json').read_text())
    teacher_tok = json.loads((teacher / 'tokenizer.json').read_text())
    shared_ids = {int(i) for i in student_tok['model']['vocab'].values()}
    shared_ids |= {int(row['id']) for row in student_tok.get('added_tokens', [])
                   if int(row['id']) in {int(x['id']) for x in teacher_tok.get('added_tokens', [])}}

    # Framework imports happen only inside the Slurm compute step.
    import jittor as jt
    import torch
    from jittor._runtime.fallback import forbid_backend_fallbacks
    with jt.runtime.scope(use_cuda=1, backend_fallback='error'), forbid_backend_fallbacks():
        fallback_before = int(jt.core.backend_fallback_count())
        assert torch.cuda.is_available() and torch.cuda.current_device() == 0
        assert isinstance(torch.ones(1, device='cuda'), jt.Var)
        import importlib.metadata
        assert importlib.metadata.version('ms-swift') == '4.5.2'
        assert importlib.metadata.version('trl') == '0.26.2'
        assert importlib.metadata.version('jittor') == '2.0.2'
        assert _sha(core) == _env('T04_GKD_EXPECTED_CORE_SHA256')

        from swift import RLHFArguments, rlhf_main
        from swift.callbacks import callbacks_map
        from swift.trainers import TrainerFactory
        from swift.rlhf_trainers import gkd_trainer as gkd_module
        from swift.rlhf_trainers.gkd_loss import TeacherOutput
        from swift.rlhf_trainers.rollout_mixin import RolloutTrainerMixin

        observer = {'rollouts': [], 'losses': [], 'teacher_outputs': [], 'compute_calls': []}
        original_rollout = RolloutTrainerMixin._generate_completions

        def observed_rollout(self, samples, *args, **kwargs):
            generated = original_rollout(self, samples, *args, **kwargs)
            texts = [str(sample.messages[-1].get('content', '')) for sample in generated]
            ids = _flatten_response_token_ids(generated)
            ids_compatible = bool(ids) and all(token in shared_ids for token in ids)
            event = {'count': len(generated), 'texts': texts, 'nonempty': all(text.strip() for text in texts),
                     'response_token_ids': ids, 'token_ids_compatible': ids_compatible}
            if not ids_compatible:
                raise AssertionError('student rollout emitted token IDs outside the shared teacher/student tokenizer map')
            observer['rollouts'].append(event)
            _trace(trace, 'student_rollout', **event)
            return generated

        monkeypatch.setattr(RolloutTrainerMixin, '_generate_completions', observed_rollout)
        original_jsd = gkd_module.GKDTrainer._compute_jsd_loss

        def observed_jsd(self, student_logits, teacher_output, labels):
            event = {'configured_topk': self.gkd_logits_topk,
                     'input_full_vocab': teacher_output.full_logits is not None,
                     'input_topk': teacher_output.is_topk_mode,
                     'student_shape': list(student_logits.shape),
                     'teacher_shape': (None if teacher_output.full_logits is None
                                       else list(teacher_output.full_logits.shape))}
            result = original_jsd(self, student_logits, teacher_output, labels)
            event['loss'] = float(result.detach().cpu().item())
            event['loss_finite'] = bool(torch.isfinite(result).all().item())
            event['loss_nonzero'] = event['loss'] != 0.0
            observer['losses'].append(event)
            _trace(trace, 'actual_gkd_jsd', **event)
            return result

        monkeypatch.setattr(gkd_module.GKDTrainer, '_compute_jsd_loss', observed_jsd)
        original_compute_loss = gkd_module.GKDTrainer.compute_loss

        def observed_compute_loss(self, *args, **kwargs):
            if args and isinstance(args[0], dict):
                inputs = args[0]
            else:
                inputs = kwargs.get('inputs', {})
            model_inputs = inputs.get('model_inputs', {}) if isinstance(inputs, dict) else {}
            ids = model_inputs.get('input_ids') if isinstance(model_inputs, dict) else None
            if ids is not None:
                actual_ids = set(int(x) for x in ids.detach().cpu().unique().tolist())
                if not actual_ids <= shared_ids:
                    raise AssertionError(f'GKD model input contains tokenizer-incompatible IDs: {sorted(actual_ids - shared_ids)[:16]}')
            result = original_compute_loss(self, *args, **kwargs)
            loss = result[0] if isinstance(result, tuple) else result
            observer['compute_calls'].append({'loss': float(loss.detach().cpu().item()),
                                              'finite': bool(torch.isfinite(loss).all().item()),
                                              'nonzero': bool((loss.detach() != 0).any().item())})
            return result

        monkeypatch.setattr(gkd_module.GKDTrainer, 'compute_loss', observed_compute_loss)
        original_gkd_loss = gkd_module.gkd_loss

        def observed_gkd_loss(student_logits, teacher_output, labels, *args, **kwargs):
            event = {'is_topk_mode': teacher_output.is_topk_mode,
                     'full_logits_present': teacher_output.full_logits is not None,
                     'topk_shape': (None if teacher_output.topk_logprobs is None
                                    else list(teacher_output.topk_logprobs.shape)),
                     'topk_k': (None if teacher_output.topk_indices is None
                                else int(teacher_output.topk_indices.shape[-1]))}
            observer['teacher_outputs'].append(event)
            _trace(trace, 'gkd_loss_input', **event)
            return original_gkd_loss(student_logits, teacher_output, labels, *args, **kwargs)

        monkeypatch.setattr(gkd_module, 'gkd_loss', observed_gkd_loss)
        callbacks_map['t04_strict_gkd_audit'] = StrictGkdCallback
        root_output.mkdir(parents=True)
        mode_records = []
        for mode, topk in (('full_vocab', None), ('topk16', 16)):
            mode_output = root_output / mode
            assert not mode_output.exists()
            StrictGkdCallback.instances.clear()
            observer['rollouts'].clear()
            observer['losses'].clear()
            observer['teacher_outputs'].clear()
            observer['compute_calls'].clear()
            args = RLHFArguments(
                rlhf_type='gkd', model_type='qwen2', model=str(student), teacher_model=str(teacher),
                teacher_model_type='qwen2', template='qwen', tuner_type='lora',
                lora_rank=8, lora_alpha=16, target_modules=['all-linear'],
                dataset=[str(dataset)], dataset_shuffle=False, train_dataloader_shuffle=False,
                split_dataset_ratio=0.0, torch_dtype='float32', fp16=False, bf16=False,
                attn_impl='eager', use_vllm=False, lmbda=1.0, seq_kd=False, beta=0.5, temperature=1.0,
                gkd_logits_topk=topk, sft_alpha=0.0, max_steps=1, num_train_epochs=1,
                per_device_train_batch_size=1, gradient_accumulation_steps=1,
                max_length=128, max_completion_length=32, eval_strategy='no',
                save_strategy='steps', save_steps=1, save_total_limit=1,
                report_to=['none'], logging_steps=1, dataset_num_proc=1,
                dataloader_num_workers=0, load_from_cache_file=False, seed=123, data_seed=123,
                callbacks=['t04_strict_gkd_audit'], output_dir=str(mode_output))
            assert args.rlhf_type == 'gkd' and args.model_type == 'qwen2'
            assert args.teacher_model == str(teacher) and args.gkd_logits_topk == topk
            selected_trainer = TrainerFactory.get_trainer_cls(args)
            assert selected_trainer is gkd_module.GKDTrainer
            _trace(trace, 'public_entrypoint', mode=mode, entrypoint='swift.rlhf_main',
                   rlhf_type=args.rlhf_type, model=str(student), teacher_model=str(teacher),
                   gkd_logits_topk=topk, torch_dtype=args.torch_dtype, max_steps=args.max_steps)
            result = rlhf_main(args)
            assert int(result.get('global_step', -1)) == 1, result
            callback = StrictGkdCallback.instances[-1]
            assert callback.audit['optimizer_steps'] == 1
            assert callback.audit['gradient_finite'] and callback.audit['gradient_nonzero']
            assert callback.audit['update_finite'] and callback.audit['update_nonzero']
            assert callback.audit['base_unchanged']
            assert observer['rollouts'] and all(event['nonempty'] and event['token_ids_compatible']
                                                for event in observer['rollouts'])
            assert len(observer['losses']) == 1 and all(event['loss_finite'] and event['loss_nonzero']
                                                        for event in observer['losses'])
            assert len(observer['compute_calls']) == 1 and all(event['finite'] and event['nonzero']
                                                               for event in observer['compute_calls'])
            if mode == 'full_vocab':
                assert all(not event['is_topk_mode'] and event['full_logits_present']
                           for event in observer['teacher_outputs'])
            else:
                assert all(event['is_topk_mode'] and event['topk_k'] == 16
                           for event in observer['teacher_outputs'])
            checkpoint = Path(result['last_model_checkpoint']).resolve()
            assert checkpoint.is_dir()
            adapter_files = sorted(p for p in checkpoint.rglob('*') if p.is_file())
            adapter_hashes = {p.relative_to(checkpoint).as_posix(): _sha(p) for p in adapter_files}
            assert any('adapter' in name for name in adapter_hashes), adapter_hashes
            reload_receipt = root_output / f'{mode}-reload.json'
            env = os.environ.copy()
            env.update(T04_GKD_MODEL=str(student), T04_GKD_CHECKPOINT=str(checkpoint),
                       T04_GKD_RELOAD_PROMPT='What is 2 plus 2? Answer briefly.',
                       T04_GKD_RELOAD_DATASET=str(dataset),
                       T04_GKD_RELOAD_RECEIPT=str(reload_receipt),
                       T04_GKD_EXPECTED_CORE=str(core),
                       T04_GKD_EXPECTED_CORE_SHA256=_env('T04_GKD_EXPECTED_CORE_SHA256'))
            del result, args
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            proc = subprocess.run([sys.executable, str(Path(_env('T04_GKD_RELOAD_SCRIPT')).resolve())],
                                  env=env, text=True, capture_output=True)
            (root_output / f'{mode}-reload.stdout.txt').write_text(proc.stdout)
            (root_output / f'{mode}-reload.stderr.txt').write_text(proc.stderr)
            if proc.returncode != 0:
                raise AssertionError(f'fresh public CUDA reload failed ({proc.returncode}): {proc.stderr[-6000:]}')
            receipt = json.loads(reload_receipt.read_text())
            assert receipt['fallback_delta'] == 0 and receipt['core_sha256'] == _env('T04_GKD_EXPECTED_CORE_SHA256')
            after_hashes = {p.relative_to(checkpoint).as_posix(): _sha(p) for p in checkpoint.rglob('*') if p.is_file()}
            assert adapter_hashes == after_hashes, 'checkpoint bytes changed during fresh reload'
            mode_records.append({'mode': mode, 'checkpoint': str(checkpoint),
                                 'adapter_hashes': adapter_hashes, 'reload': receipt,
                                 'callback': callback.audit})
            _trace(trace, 'mode_complete', mode=mode, global_step=1,
                   checkpoint=str(checkpoint), checkpoint_files=adapter_hashes,
                   fallback_delta=receipt['fallback_delta'], callback=callback.audit)
            del callback
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fallback_after = int(jt.core.backend_fallback_count())
        assert fallback_before == 0 and fallback_after == fallback_before
        assert len(mode_records) == 2
        _trace(trace, 'strict_complete', modes=mode_records, fallback_before=fallback_before,
               fallback_after=fallback_after, core_sha256=_sha(core))
