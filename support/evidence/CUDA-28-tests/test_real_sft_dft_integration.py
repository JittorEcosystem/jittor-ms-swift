"""Real-model integration regression for the public Swift SFT DFT path.

Unlike the fixed-logit component regression, this test loads the checkpoint
from the completed public CLI run, builds the production Swift SFT pipeline
and Seq2SeqTrainer, obtains a real encoded batch, runs the model forward, and
checks the dispatched DFT loss against CE * exp(-CE) on those logits.
"""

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
        compute_loss = Seq2SeqTrainer.compute_loss
        while hasattr(compute_loss, "__wrapped__"):
            compute_loss = compute_loss.__wrapped__
        helper_namespace = compute_loss.__globals__
        original_helper = helper_namespace["per_token_loss_func"]

        def record_real_dft_call(outputs, labels, *call_args, **call_kwargs):
            helper_calls.append(bool(call_kwargs.get("enable_dft_loss", False)))
            captured["logits"] = outputs.logits.detach().float()
            captured["labels"] = labels.detach()
            return original_helper(outputs, labels, *call_args, **call_kwargs)

        captured = {}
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
        ce = F.cross_entropy(flat_logits, shifted_labels, ignore_index=-100, reduction="none")
        expected_dft = ce * torch.exp(-ce)
        actual_dft = outputs.loss.detach().reshape(-1)
        # The compat CUDA reduction differs by a few ulps for very small
        # per-token losses on the full 151k-token vocabulary. Keep a tight
        # absolute bound while comparing the executed loss to the formula.
        torch.testing.assert_close(actual_dft, expected_dft, rtol=1e-5, atol=3e-6)

        # Prove this path returned the DFT objective rather than ordinary CE.
        active = shifted_labels != -100
        assert bool(active.any().item())
        assert not torch.allclose(actual_dft[active], ce[active], rtol=1e-5, atol=1e-6)
        assert np.isfinite(float(loss.detach().item()))
        fallback_after = int(jt.core.backend_fallback_count())
        assert fallback_after == fallback_before

        actual = actual_dft.detach().cpu().numpy().astype(np.float32)
        expected = expected_dft.detach().cpu().numpy().astype(np.float32)
        receipt = {
            "nodeid": "support/evidence/CUDA-28-tests/test_real_sft_dft_integration.py::test_real_checkpoint_runs_public_sft_dft_compute_loss",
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
            "mean_dft_loss": float(actual_dft.mean().item()),
            "mean_cross_entropy": float(ce[active].mean().item()),
            "mean_absolute_error_to_formula": float(np.mean(np.abs(actual - expected))),
            "allclose_to_dft_formula": bool(np.allclose(actual, expected, rtol=1e-5, atol=3e-6)),
            "distinct_from_cross_entropy": True,
            "fallback_before": fallback_before,
            "fallback_after": fallback_after,
            "runtime_identity": identity,
        }

    Path(os.environ["CUDA28_REAL_INTEGRATION_RECEIPT"]).write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
