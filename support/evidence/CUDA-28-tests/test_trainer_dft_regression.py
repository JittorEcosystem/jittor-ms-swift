"""CUDA regression for the pinned public ms-swift DFT trainer path.

This supplements the pinned upstream snapshot because its tests have no DFT
case. It exercises Seq2SeqTrainer.compute_loss with real SftArguments and
compares the dispatched per-token DFT loss against the saved native-PyTorch
fixed-logit oracle. It is deliberately task-scoped and is not an upstream test.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[3]


def test_public_trainer_dispatches_dft_and_matches_native_oracle(monkeypatch):
    from runtime_context import runtime

    with runtime("jittor", "cuda", "ms-swift", "4.5.2") as (torch, jt, identity):
        from swift import SftArguments
        from swift.trainers import Seq2SeqTrainer

        dft_calls = []
        compute_loss = getattr(Seq2SeqTrainer.compute_loss, "__wrapped__", Seq2SeqTrainer.compute_loss)
        loss_namespace = compute_loss.__globals__
        original_per_token_loss_func = loss_namespace["per_token_loss_func"]

        def record_dft_dispatch(outputs, labels_arg, *call_args, **call_kwargs):
            dft_calls.append(bool(call_kwargs.get("enable_dft_loss", False)))
            return original_per_token_loss_func(outputs, labels_arg, *call_args, **call_kwargs)

        monkeypatch.setitem(loss_namespace, "per_token_loss_func", record_dft_dispatch)

        model_path = Path(os.environ["CUDA28_MODEL"])
        assert model_path.is_dir(), model_path
        args = SftArguments(
            model=str(model_path),
            dataset=[os.environ["CUDA28_DATASET"]],
            tuner_type="full",
            enable_dft_loss=True,
        )
        assert args.enable_dft_loss is True

        logits = torch.arange(170, dtype=torch.float32).reshape(2, 5, 17) / 31.0 - 2.0
        labels = torch.tensor([[1, 3, 4, 5, 6], [2, 7, 8, 9, 10]], dtype=torch.long)
        logits = logits.cuda()
        labels = labels.cuda()

        class Model:
            training = True
            model_info = SimpleNamespace(is_moe_model=False)

            def _get_name(self):
                return "Cuda28DftRegressionModel"

        model = Model()

        class Template:
            sequence_parallel_size = 1
            padding_free = False

            def compute_sft_loss(self, model_arg, inputs, num_items_in_batch=None, trainer=None):
                assert model_arg is model
                return SimpleNamespace(logits=logits, loss=None)

        class Accelerator:
            @staticmethod
            def unwrap_model(model_arg):
                return model_arg

        trainer = SimpleNamespace(
            args=args,
            model=model,
            template=Template(),
            accelerator=Accelerator(),
            label_smoother=None,
            custom_metrics={"train": {}, "eval": {}},
            model_accepts_loss_kwargs=False,
            _compute_acc=lambda *args, **kwargs: None,
        )

        fallback_before = int(jt.core.backend_fallback_count())
        loss, outputs = Seq2SeqTrainer.compute_loss(
            trainer,
            model,
            {"labels": labels},
            return_outputs=True,
        )
        jt.sync_all()
        actual = np.asarray(outputs.loss.detach().cpu().numpy(), dtype=np.float32)
        reduced = float(loss.detach().cpu().item())
        loss_device = str(outputs.loss.device)
        assert dft_calls == [True]
        assert loss_device.split(":")[0] == "cuda", loss_device

        oracle_path = ROOT / "evidence/CUDA-28/fixed-logits-native.json"
        oracle = json.loads(oracle_path.read_text())
        expected = np.asarray(oracle["values"], dtype=np.float32)
        assert oracle["stage"] == "native"
        assert oracle["enable_dft_loss"] is True
        assert actual.shape == expected.shape == (10,)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        assert np.isfinite(reduced)
        assert int(jt.core.backend_fallback_count()) == fallback_before

    receipt_path = Path(os.environ["CUDA28_TEST_RECEIPT"])
    receipt_path.write_text(
        json.dumps(
            {
                "nodeid": "support/evidence/CUDA-28-tests/test_trainer_dft_regression.py::test_public_trainer_dispatches_dft_and_matches_native_oracle",
                "enable_dft_loss": args.enable_dft_loss,
                "dft_helper_calls": dft_calls,
                "loss_shape": list(actual.shape),
                "reduced_loss": reduced,
                "max_abs_error": float(np.max(np.abs(actual - expected))),
                "allclose": bool(np.allclose(actual, expected, rtol=1e-5, atol=1e-6)),
                "loss_device": loss_device,
                "runtime_identity": identity,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

