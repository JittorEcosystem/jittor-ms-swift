"""Real-model integration regression for the public Swift SFT DFT path.

Unlike the fixed-logit component regression, this test loads the checkpoint
from the completed public CLI run, builds the production Swift SFT pipeline
and Seq2SeqTrainer, obtains a real encoded batch, runs the model forward, and
checks the dispatched DFT loss against CE * exp(-CE) on those logits.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def test_real_checkpoint_runs_public_sft_dft_compute_loss(monkeypatch):
    from runtime_context import runtime

    checkpoint = Path(os.environ["CUDA28_CHECKPOINT"])
    dataset_path = Path(os.environ["CUDA28_DATASET"])
    assert checkpoint.is_dir(), checkpoint
    assert (checkpoint / "model.safetensors").is_file()
    assert (checkpoint / "tokenizer.json").is_file()

    with runtime("jittor", "cuda", "ms-swift", "4.5.2") as (torch, jt, identity):
        from swift import SftArguments
        from swift.pipelines.train.sft import SwiftSft
        from swift.trainers import Seq2SeqTrainer, TrainerFactory
        import torch.nn.functional as F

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
        assert args.enable_dft_loss is True

        # This is the production SFT initializer: it loads the checkpoint,
        # tokenizer and training template through the public Swift APIs.
        pipeline = SwiftSft(args)
        train_dataset, eval_dataset = pipeline._prepare_dataset()
        assert len(train_dataset) > 0
        pipeline.model = pipeline.prepare_model(
            args,
            pipeline.model,
            template=pipeline.template,
            train_dataset=train_dataset,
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
        capture_helper_ce = {"enabled": False}
        compute_loss = Seq2SeqTrainer.compute_loss
        while hasattr(compute_loss, "__wrapped__"):
            compute_loss = compute_loss.__wrapped__
        helper_namespace = compute_loss.__globals__
        original_helper = helper_namespace["per_token_loss_func"]
        original_cross_entropy = F.cross_entropy

        def record_helper_cross_entropy(*call_args, **call_kwargs):
            result = original_cross_entropy(*call_args, **call_kwargs)
            if capture_helper_ce["enabled"]:
                # Copy synchronously before Swift's in-place `loss *= p`.
                captured["helper_ce"] = np.asarray(result.detach().cpu().numpy()).copy()
            return result

        monkeypatch.setattr(F, "cross_entropy", record_helper_cross_entropy)

        def record_real_dft_call(outputs, labels, *call_args, **call_kwargs):
            helper_calls.append(bool(call_kwargs.get("enable_dft_loss", False)))
            captured["logits"] = outputs.logits.detach().float()
            captured["labels"] = labels.detach()
            capture_helper_ce["enabled"] = True
            try:
                return original_helper(outputs, labels, *call_args, **call_kwargs)
            finally:
                capture_helper_ce["enabled"] = False

        monkeypatch.setitem(helper_namespace, "per_token_loss_func", record_real_dft_call)

        batch = next(iter(trainer.get_train_dataloader()))
        inputs = trainer._prepare_inputs(batch)
        fallback_before = int(jt.core.backend_fallback_count())
        loss, outputs = trainer.compute_loss(
            trainer.model,
            inputs,
            return_outputs=True,
        )
        jt.sync_all()

        assert helper_calls == [True]
        assert captured["logits"].ndim == 3
        assert captured["labels"].ndim == 2
        assert str(captured["logits"].device).split(":")[0] == "cuda"
        assert str(outputs.loss.device).split(":")[0] == "cuda"
        assert outputs.loss.ndim == 1

        shifted_labels = torch.roll(captured["labels"], shifts=-1, dims=-1).reshape(-1)
        flat_logits = captured["logits"].reshape(-1, captured["logits"].shape[-1])
        independent_ce = F.cross_entropy(flat_logits, shifted_labels, ignore_index=-100, reduction="none")
        independent_dft = independent_ce * torch.exp(-independent_ce)

        # Prove this path returned the DFT objective rather than ordinary CE.
        active = shifted_labels != -100
        assert bool(active.any().item())
        assert np.isfinite(float(loss.detach().item()))
        fallback_after = int(jt.core.backend_fallback_count())
        assert fallback_after == fallback_before

        actual = np.asarray(outputs.loss.detach().reshape(-1).cpu().numpy(), dtype=np.float32)
        helper_ce = np.asarray(captured["helper_ce"], dtype=np.float32).reshape(-1)
        independent_ce_np = np.asarray(independent_ce.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
        independent_dft_np = np.asarray(independent_dft.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
        logits_np = np.asarray(captured["logits"].detach().cpu().numpy(), dtype=np.float32).reshape(-1, captured["logits"].shape[-1])
        labels_np = np.asarray(shifted_labels.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
        active_np = labels_np != -100

        # Independent FP64 reference: stable CPU logsumexp over the actual
        # logits emitted by the saved checkpoint. Ignore masked labels exactly.
        logits64 = logits_np.astype(np.float64)
        row_max = logits64.max(axis=1)
        log_z64 = row_max + np.log(np.exp(logits64 - row_max[:, None]).sum(axis=1, dtype=np.float64))
        safe_labels = np.where(active_np, labels_np, 0)
        ce64 = log_z64 - logits64[np.arange(len(labels_np)), safe_labels]
        ce64 = np.where(active_np, ce64, 0.0)
        dft64 = ce64 * np.exp(-ce64)
        dft64 = np.where(active_np, dft64, 0.0)
        dft64_f32 = dft64.astype(np.float32)

        def ulp_distance_f32(left, right):
            left_bits = np.asarray(left, dtype=np.float32).view(np.int32).astype(np.int64)
            right_bits = np.asarray(right, dtype=np.float32).view(np.int32).astype(np.int64)
            return np.abs(left_bits - right_bits)

        abs64 = np.abs(actual.astype(np.float64) - dft64)
        rel64 = abs64 / np.maximum(np.abs(dft64), np.finfo(np.float64).tiny)
        abs32 = np.abs(actual.astype(np.float64) - independent_dft_np.astype(np.float64))
        rel32 = abs32 / np.maximum(np.abs(independent_dft_np.astype(np.float64)), np.finfo(np.float64).tiny)
        per_token = []
        for index in range(len(actual)):
            per_token.append({
                "index": index,
                "label_id": int(labels_np[index]),
                "active": bool(active_np[index]),
                "actual_dft": float(actual[index]),
                "captured_helper_ce_before_inplace_dft": float(helper_ce[index]),
                "fp32_independent_ce": float(independent_ce_np[index]),
                "fp32_independent_dft": float(independent_dft_np[index]),
                "fp64_stable_ce": float(ce64[index]),
                "fp64_stable_dft": float(dft64[index]),
                "abs_error_to_fp32_dft": float(abs32[index]),
                "relative_error_to_fp32_dft": float(rel32[index]),
                "ulp_to_fp32_dft": int(ulp_distance_f32(actual[index], independent_dft_np[index])),
                "abs_error_to_fp64_dft": float(abs64[index]),
                "relative_error_to_fp64_dft": float(rel64[index]),
                "ulp_to_fp64_dft_rounded_f32": int(ulp_distance_f32(actual[index], dft64_f32[index])),
            })

        numeric_path = Path(os.environ["CUDA28_NUMERIC_ARRAYS"])
        numeric_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            numeric_path,
            logits_fp32=logits_np,
            shifted_labels=labels_np,
            active_mask=active_np,
            actual_dft=actual,
            captured_helper_ce=helper_ce,
            independent_fp32_ce=independent_ce_np,
            independent_fp32_dft=independent_dft_np,
            independent_fp64_ce=ce64,
            independent_fp64_dft=dft64,
        )

        receipt = {
            "nodeid": "support/evidence/CUDA-28-tests/test_real_sft_dft_integration.py::test_real_checkpoint_runs_public_sft_dft_compute_loss",
            "acceptance_atol": 1e-6,
            "acceptance_rtol": 1e-5,
            "checkpoint": str(checkpoint),
            "model_class": type(pipeline.model).__name__,
            "trainer_class": type(trainer).__name__,
            "template_class": type(pipeline.template).__name__,
            "enable_dft_loss": args.enable_dft_loss,
            "helper_calls": helper_calls,
            "logits_shape": list(captured["logits"].shape),
            "loss_shape": list(outputs.loss.shape),
            "logits_device": str(captured["logits"].device),
            "loss_device": str(outputs.loss.device),
            "mean_dft_loss": float(actual[active_np].mean()),
            "mean_cross_entropy": float(helper_ce[active_np].mean()),
            "mean_absolute_error_to_fp32_dft": float(abs32[active_np].mean()),
            "max_absolute_error_to_fp32_dft": float(abs32[active_np].max()),
            "max_relative_error_to_fp32_dft": float(rel32[active_np].max()),
            "max_ulp_to_fp32_dft": int(ulp_distance_f32(actual[active_np], independent_dft_np[active_np]).max()),
            "mean_absolute_error_to_fp64_dft": float(abs64[active_np].mean()),
            "max_absolute_error_to_fp64_dft": float(abs64[active_np].max()),
            "max_relative_error_to_fp64_dft": float(rel64[active_np].max()),
            "max_ulp_to_fp64_dft_rounded_f32": int(ulp_distance_f32(actual[active_np], dft64_f32[active_np]).max()),
            "passes_original_atol_1e-6_gate": bool(np.allclose(actual, dft64_f32, rtol=1e-5, atol=1e-6)),
            "distinct_from_cross_entropy": bool(not np.allclose(actual[active_np], helper_ce[active_np], rtol=1e-5, atol=1e-6)),
            "per_token": per_token,
            "numeric_arrays_path": str(numeric_path),
            "numeric_arrays_sha256": hashlib.sha256(numeric_path.read_bytes()).hexdigest(),
            "fallback_before": fallback_before,
            "fallback_after": fallback_after,
            "runtime_identity": identity,
        }
        Path(os.environ["CUDA28_REAL_INTEGRATION_RECEIPT"]).write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )

        # Keep the originally requested gate. The previous 3e-6 run is only a
        # diagnostic attempt and cannot promote this integration test.
        np.testing.assert_allclose(actual, dft64_f32, rtol=1e-5, atol=1e-6)
        assert receipt["distinct_from_cross_entropy"]
