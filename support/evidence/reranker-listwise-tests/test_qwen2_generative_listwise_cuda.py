"""Three-step CUDA regression for generative listwise reranking.

This downstream test adapts the preserved Qwen2-0.5B fixed-token fixture. It
checks that every candidate score stays paired with its candidate ID through
the public Swift RerankerTrainer and that listwise loss uses the positive row
as the target. It does not measure semantic ranking quality.
"""

import json
import os
from pathlib import Path

import numpy as np


def _rows(tensor):
    return tensor.detach().cpu().tolist()


def _candidate_fixture():
    rows = []
    candidate_ids_by_tokens = {}
    expected_candidate_order = []
    for query_index in range(6):
        positive = [1 + query_index, 2, 3, 4, 5, 6, 7, 8]
        negative = [9 + query_index, 10, 11, 12, 13, 14, 15, 16]
        candidate_ids_by_tokens[tuple(positive)] = f"q{query_index}:positive"
        candidate_ids_by_tokens[tuple(negative)] = f"q{query_index}:negative"
        expected_candidate_order.extend([
            f"q{query_index}:positive",
            f"q{query_index}:negative",
        ])
        rows.append({
            "input_ids": [positive, negative],
            "attention_mask": [[1] * 8, [1] * 8],
            "labels": [1, 0],
        })
    return rows, candidate_ids_by_tokens, expected_candidate_order


def test_qwen2_generative_listwise_three_steps_preserve_candidate_binding():
    import jittor as jt
    from jittor._runtime.fallback import forbid_backend_fallbacks

    jt.flags.use_cuda = 1
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
        import torch
        from datasets import Dataset
        from swift.model import get_model_processor
        from swift.template import get_template
        from swift.trainers import RerankerTrainer, TrainingArguments
        from transformers import TrainerCallback

        assert hasattr(torch, "_torch_compat_install_context"), "Jittor Torch shim is not active"
        assert torch.cuda.is_available(), "CUDA is required for this test"
        torch.manual_seed(42)

        model_path = Path(os.environ["RERANKER_MODEL"]).resolve()
        audit_path = Path(os.environ["RERANKER_AUDIT_JSON"]).resolve()
        assert model_path.is_dir(), f"existing local model cache is required: {model_path}"

        model, processor = get_model_processor(
            str(model_path),
            torch_dtype=torch.float32,
            device_map="cuda:0",
            model_type="qwen2",
            attn_impl="eager",
            download_model=False,
            task_type="generative_reranker",
        )
        model.config.pad_token_id = 0
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name == "model.norm.weight")
        trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        assert trainable_names == ["model.norm.weight"], trainable_names
        assert all(parameter.device.type == "cuda" for parameter in model.parameters())

        template = get_template(processor, template_type="qwen", max_length=32)
        template.set_mode("train")
        assert template.task_type == "generative_reranker", template.task_type

        fixture, candidate_ids_by_tokens, expected_order = _candidate_fixture()
        dataset = Dataset.from_list(fixture)
        run_dir = audit_path.parent
        arguments = TrainingArguments(
            output_dir=str(run_dir / "trainer"),
            max_steps=3,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=1e-5,
            lr_scheduler_type="constant",
            max_grad_norm=0.0,
            loss_type="listwise_reranker",
            dataloader_num_workers=0,
            dataloader_persistent_workers=False,
            train_dataloader_shuffle=False,
            report_to=[],
            save_strategy="no",
            logging_steps=1,
            disable_tqdm=True,
            fp16=False,
            bf16=False,
            gradient_checkpointing=False,
            check_model=False,
            seed=42,
        )
        optimizer = torch.optim.SGD([model.model.norm.weight], lr=1e-5)
        records = {}
        forward_count = 0
        initial_parameter = model.model.norm.weight.detach().clone()
        previous_parameter = initial_parameter.clone()
        fallback_before = jt.core.backend_fallback_count()

        def identify_candidates(input_ids):
            signatures = [tuple(int(token) for token in row) for row in _rows(input_ids)]
            ids = [candidate_ids_by_tokens.get(signature) for signature in signatures]
            assert all(candidate_id is not None for candidate_id in ids), signatures
            return ids

        def capture_model_call(module, inputs, kwargs, output):
            nonlocal forward_count
            step = forward_count
            assert "labels" not in kwargs, "labels must be handled by RerankerTrainer"
            input_ids = kwargs["input_ids"]
            attention_mask = kwargs["attention_mask"]
            assert bool(torch.all(attention_mask == 1).item()), "fixture expects unpadded candidate rows"
            logits = output.logits.detach().float().cpu().numpy().copy()
            assert logits.ndim == 3 and logits.shape[1:] == (8, 1), logits.shape
            scores = logits[:, -1, 0]
            assert np.isfinite(scores).all()
            candidate_ids = identify_candidates(input_ids)
            records.setdefault(step, {})["model_call"] = {
                "candidate_ids": candidate_ids,
                "input_ids": _rows(input_ids),
                "scores": scores.astype(float).tolist(),
            }
            forward_count += 1

        hook = model.register_forward_hook(capture_model_call, with_kwargs=True)

        class UpdateAudit(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                step = state.global_step
                gradient = model.model.norm.weight.grad
                assert gradient is not None
                gradient_values = gradient.detach().float().cpu().numpy()
                assert np.isfinite(gradient_values).all()
                assert np.count_nonzero(gradient_values) > 0
                records.setdefault(step, {})["gradient"] = {
                    "norm": float(np.linalg.norm(gradient_values)),
                    "nonzero": int(np.count_nonzero(gradient_values)),
                }

            def on_step_end(self, args, state, control, **kwargs):
                nonlocal previous_parameter
                step = state.global_step - 1
                current = model.model.norm.weight.detach().clone()
                delta = (current - previous_parameter).float().cpu().numpy()
                assert np.isfinite(delta).all()
                assert np.count_nonzero(delta) > 0
                records.setdefault(step, {})["update"] = {
                    "delta_norm": float(np.linalg.norm(delta)),
                    "changed": int(np.count_nonzero(delta)),
                }
                previous_parameter = current

        class CandidateAuditedRerankerTrainer(RerankerTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                step = forward_count
                input_ids = inputs["input_ids"]
                labels = inputs.get("labels")
                assert labels is not None
                candidate_ids = identify_candidates(input_ids)
                label_values = [int(value) for value in _rows(labels)]
                assert label_values == [1, 0, 1, 0], label_values
                assert candidate_ids == expected_order[step * 4:(step + 1) * 4], candidate_ids
                for candidate_id, label in zip(candidate_ids, label_values):
                    assert label == int(candidate_id.endswith(":positive")), (candidate_id, label)

                result = super().compute_loss(
                    model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
                loss = result[0] if return_outputs else result
                assert bool(torch.isfinite(loss).all().item())
                records.setdefault(step, {})["trainer"] = {
                    "candidate_ids": candidate_ids,
                    "labels": label_values,
                    "loss": float(loss.detach().float().cpu().item()),
                }
                return result

        trainer = CandidateAuditedRerankerTrainer(
            model=model,
            args=arguments,
            template=template,
            train_dataset=dataset,
            optimizers=(optimizer, None),
        )
        assert trainer.compute_loss_func is not None
        trainer.add_callback(UpdateAudit())
        train_result = trainer.train()
        hook.remove()

        assert trainer.state.global_step == 3
        assert forward_count == 3
        assert set(records) == {0, 1, 2}
        for step in range(3):
            record = records[step]
            call = record["model_call"]
            trainer_record = record["trainer"]
            assert call["candidate_ids"] == trainer_record["candidate_ids"]
            scores = np.asarray(call["scores"], dtype=np.float64)
            manual_group_losses = []
            rankings = []
            for group_index in range(2):
                offset = group_index * 2
                group_scores = scores[offset:offset + 2]
                group_ids = call["candidate_ids"][offset:offset + 2]
                # Independent two-candidate cross-entropy with the positive at index 0.
                manual_group_losses.append(float(np.logaddexp.reduce(group_scores) - group_scores[0]))
                rankings.append([
                    item[1] for item in sorted(
                        zip(group_scores.tolist(), group_ids), key=lambda item: (-item[0], item[1]))
                ])
            manual_loss = float(np.mean(manual_group_losses))
            np.testing.assert_allclose(trainer_record["loss"], manual_loss, rtol=1e-5, atol=1e-6)
            record["independent_listwise_check"] = {
                "manual_loss": manual_loss,
                "candidate_rankings_by_score": rankings,
            }
            assert record["gradient"]["norm"] > 0.0
            assert record["update"]["delta_norm"] > 0.0

        fallback_after = jt.core.backend_fallback_count()
        fallback_delta = int(fallback_after - fallback_before)
        assert fallback_delta == 0
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "status": "passed",
            "task_path": "examples/train/reranker",
            "task_type": "generative_reranker",
            "loss_type": "listwise_reranker",
            "model": str(model_path),
            "steps": trainer.state.global_step,
            "optimizer": "SGD",
            "learning_rate": 1e-5,
            "trainable_parameters": trainable_names,
            "candidate_fixture": {
                "origin": "preserved historical Qwen2-0.5B three-step fixed-token fixture",
                "queries": 6,
                "candidates_per_query": 2,
                "candidate_ids": expected_order,
            },
            "steps_audit": [records[step] for step in range(3)],
            "train_metrics": train_result.metrics,
            "fallback_before": int(fallback_before),
            "fallback_after": int(fallback_after),
            "fallback_delta": fallback_delta,
            "checkpoint_saved": False,
            "semantic_ranking_quality_claimed": False,
        }
        audit_path.write_text(json.dumps(result, indent=2) + "\n")
