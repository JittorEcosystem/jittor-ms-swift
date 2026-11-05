"""Uninstrumented production-path numerics for real-checkpoint DFT SFT.

This test intentionally does not synchronously inspect logits or CE inside
the helper, because forcing a materialization there can change Jittor's lazy
execution graph. It observes only the DFT flag, then snapshots results after
the real trainer forward has completed.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def test_real_checkpoint_public_sft_dft_matches_fp64_reference(monkeypatch):
    from runtime_context import runtime

    checkpoint = Path(os.environ["CUDA28_CHECKPOINT"])
    dataset_path = Path(os.environ["CUDA28_DATASET"])
    assert checkpoint.is_dir()
    assert (checkpoint / "model.safetensors").is_file()
    assert (checkpoint / "tokenizer.json").is_file()

    with runtime("jittor", "cuda", "ms-swift", "4.5.2") as (torch, jt, identity):
        from swift import SftArguments
        from swift.pipelines.train.sft import SwiftSft
        from swift.trainers import Seq2SeqTrainer, TrainerFactory

        args = SftArguments(
            model=str(checkpoint),
            dataset=[str(dataset_path)],
            dataset_num_proc=1,
            load_from_cache_file=False,
            tuner_type="full",
            enable_dft_loss=True,
            max_length=64,
            per_device_train_batch_size=1,
            dataloader_num_workers=0,
            report_to="none",
            save_strategy="no",
            output_dir=os.environ["CUDA28_ITEST_OUTPUT"],
        )

        pipeline = SwiftSft(args)
        train_dataset, eval_dataset = pipeline._prepare_dataset()
        pipeline.model = pipeline.prepare_model(
            args, pipeline.model, template=pipeline.template, train_dataset=train_dataset
        )
        trainer_cls = TrainerFactory.get_trainer_cls(args)
        assert trainer_cls is Seq2SeqTrainer
        trainer = trainer_cls(
            model=pipeline.model,
            args=args.training_args,
            template=pipeline.template,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            **pipeline._get_trainer_kwargs(),
        )

        helper_calls = []
        captured = {}
        compute_loss = Seq2SeqTrainer.compute_loss
        while hasattr(compute_loss, "__wrapped__"):
            compute_loss = compute_loss.__wrapped__
        namespace = compute_loss.__globals__
        original_helper = namespace["per_token_loss_func"]

        def observe_flag_only(outputs, labels, *call_args, **call_kwargs):
            helper_calls.append(bool(call_kwargs.get("enable_dft_loss", False)))
            # Do not materialize outputs or labels until the trainer returns.
            captured["labels"] = labels.detach()
            return original_helper(outputs, labels, *call_args, **call_kwargs)

        monkeypatch.setitem(namespace, "per_token_loss_func", observe_flag_only)

        batch = next(iter(trainer.get_train_dataloader()))
        inputs = trainer._prepare_inputs(batch)
        fallback_before = int(jt.core.backend_fallback_count())
        loss, outputs = trainer.compute_loss(trainer.model, inputs, return_outputs=True)
        jt.sync_all()

        actual = np.asarray(outputs.loss.detach().reshape(-1).cpu().numpy(), dtype=np.float32)
        logits_np = np.asarray(outputs.logits.detach().float().cpu().numpy(), dtype=np.float32)
        labels_raw = np.asarray(captured["labels"].cpu().numpy(), dtype=np.int64)
        shifted_labels = np.roll(labels_raw, -1, axis=-1).reshape(-1)
        logits = logits_np.reshape(-1, logits_np.shape[-1])
        active = shifted_labels != -100

        max_logits = logits.max(axis=1).astype(np.float64)
        logits64 = logits.astype(np.float64)
        log_z64 = max_logits + np.log(
            np.exp(logits64 - max_logits[:, None]).sum(axis=1, dtype=np.float64)
        )
        safe_labels = np.where(active, shifted_labels, 0)
        ce64 = log_z64 - logits64[np.arange(len(shifted_labels)), safe_labels]
        ce64 = np.where(active, ce64, 0.0)
        dft64 = np.where(active, ce64 * np.exp(-ce64), 0.0)
        dft64_f32 = dft64.astype(np.float32)

        logits32 = logits.astype(np.float32)
        max32 = logits32.max(axis=1)
        sum32 = np.exp(logits32 - max32[:, None]).sum(axis=1, dtype=np.float32)
        ce32 = (max32 + np.log(sum32).astype(np.float32)
                - logits32[np.arange(len(shifted_labels)), safe_labels])
        ce32 = np.where(active, ce32, np.float32(0.0))
        dft32 = np.where(active, ce32 * np.exp(-ce32).astype(np.float32), np.float32(0.0))

        def ulp_distance_f32(left, right):
            a = np.asarray(left, dtype=np.float32).view(np.int32).astype(np.int64)
            b = np.asarray(right, dtype=np.float32).view(np.int32).astype(np.int64)
            return np.abs(a - b)

        abs64 = np.abs(actual.astype(np.float64) - dft64)
        rel64 = abs64 / np.maximum(np.abs(dft64), np.finfo(np.float64).tiny)
        abs32 = np.abs(actual.astype(np.float64) - dft32.astype(np.float64))
        rel32 = abs32 / np.maximum(np.abs(dft32.astype(np.float64)), np.finfo(np.float64).tiny)
        per_token = []
        for i in range(len(actual)):
            per_token.append({
                "index": i,
                "label_id": int(shifted_labels[i]),
                "active": bool(active[i]),
                "actual_dft": float(actual[i]),
                "fp32_stable_ce": float(ce32[i]),
                "fp32_stable_dft": float(dft32[i]),
                "fp64_stable_ce": float(ce64[i]),
                "fp64_stable_dft": float(dft64[i]),
                "abs_error_to_fp32_dft": float(abs32[i]),
                "relative_error_to_fp32_dft": float(rel32[i]),
                "ulp_to_fp32_dft": int(ulp_distance_f32(actual[i], dft32[i])),
                "abs_error_to_fp64_dft": float(abs64[i]),
                "relative_error_to_fp64_dft": float(rel64[i]),
                "ulp_to_fp64_dft_rounded_f32": int(ulp_distance_f32(actual[i], dft64_f32[i])),
            })

        array_path = Path(os.environ["CUDA28_NUMERIC_ARRAYS"])
        array_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            array_path,
            logits_fp32=logits,
            shifted_labels=shifted_labels,
            active_mask=active,
            actual_dft=actual,
            stable_fp32_ce=ce32,
            stable_fp32_dft=dft32,
            stable_fp64_ce=ce64,
            stable_fp64_dft=dft64,
        )

        fallback_after = int(jt.core.backend_fallback_count())
        receipt = {
            "nodeid": "support/evidence/CUDA-28-tests/test_real_sft_dft_production_path.py::test_real_checkpoint_public_sft_dft_matches_fp64_reference",
            "checkpoint": str(checkpoint),
            "model_class": type(pipeline.model).__name__,
            "trainer_class": type(trainer).__name__,
            "template_class": type(pipeline.template).__name__,
            "helper_calls": helper_calls,
            "enable_dft_loss": args.enable_dft_loss,
            "logits_shape": list(logits_np.shape),
            "loss_shape": list(actual.shape),
            "logits_device": str(outputs.logits.device),
            "loss_device": str(outputs.loss.device),
            "active_tokens": int(active.sum()),
            "fallback_before": fallback_before,
            "fallback_after": fallback_after,
            "strict_gate": {"rtol": 1e-5, "atol": 1e-6, "reference": "independent stable FP64 logsumexp"},
            "strict_fp64_gate_passed": bool(np.allclose(actual, dft64_f32, rtol=1e-5, atol=1e-6)),
            "max_absolute_error_to_fp32_dft": float(abs32[active].max()),
            "max_relative_error_to_fp32_dft": float(rel32[active].max()),
            "max_ulp_to_fp32_dft": int(ulp_distance_f32(actual[active], dft32[active]).max()),
            "max_absolute_error_to_fp64_dft": float(abs64[active].max()),
            "max_relative_error_to_fp64_dft": float(rel64[active].max()),
            "max_ulp_to_fp64_dft_rounded_f32": int(ulp_distance_f32(actual[active], dft64_f32[active]).max()),
            "per_token": per_token,
            "numeric_arrays_path": str(array_path),
            "numeric_arrays_sha256": hashlib.sha256(array_path.read_bytes()).hexdigest(),
            "runtime_identity": identity,
        }
        Path(os.environ["CUDA28_REAL_INTEGRATION_RECEIPT"]).write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )

        assert helper_calls == [True]
        assert str(outputs.loss.device).split(":")[0] == "cuda"
        assert np.isfinite(float(loss.detach().item()))
        assert fallback_after == fallback_before
        np.testing.assert_allclose(actual, dft64_f32, rtol=1e-5, atol=1e-6)
