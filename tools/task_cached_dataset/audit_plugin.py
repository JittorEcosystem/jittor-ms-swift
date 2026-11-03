"""Auditors for the CUDA-19 public cached-dataset round trip.

Loaded through ms-swift's public ``--external_plugins`` option. The wrappers
observe public dataset loading and Trainer callbacks; they do not replace the
export, preprocessing, loss, backward, or optimizer implementations.
"""

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np


def _write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    temporary.replace(target)


def _array_sha256(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _trainable_hashes(model):
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            value = parameter.detach().float().cpu().numpy()
            result[name] = _array_sha256(value)
    return result


def _audit_cached_dataset():
    import swift.pipelines.train.sft as sft_module

    original = sft_module.get_cached_dataset

    def observed(args):
        expected_path = Path(os.environ["CUDA19_CACHE_TRAIN"]).resolve()
        paths = [Path(path).resolve() for path in args.cached_dataset]
        if paths != [expected_path]:
            raise AssertionError(f"unexpected cached_dataset paths: {paths!r}")
        if args.dataset or args.val_dataset:
            raise AssertionError("training must consume the exported cache only")

        train_datasets, val_datasets = original(args)
        if len(train_datasets) != 1 or val_datasets:
            raise AssertionError("expected one cached train dataset and no validation set")
        dataset = train_datasets[0]
        expected_count = int(os.environ["CUDA19_EXPECTED_SAMPLE_COUNT"])
        if len(dataset) != expected_count:
            raise AssertionError(f"cached sample count {len(dataset)} != {expected_count}")
        columns = list(dataset.column_names)
        if not {"messages", "dataset", "lengths"}.issubset(columns):
            raise AssertionError(f"unexpected upstream public cache columns: {columns}")
        rows = []
        for index in range(len(dataset)):
            row = dataset[index]
            raw_length = row["lengths"]
            if isinstance(raw_length, (list, tuple, np.ndarray)):
                raw_length = int(np.asarray(raw_length).reshape(-1)[0])
            if int(raw_length) <= 0 or not row["messages"]:
                raise AssertionError(f"empty or malformed raw cached sample at index {index}")
            rows.append({
                "index": index,
                "raw_message_sha256": hashlib.sha256(json.dumps(
                    row["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
                "raw_length": int(raw_length),
            })

        receipt = {
            "cache_branch_called": True,
            "cached_dataset_paths": [str(path) for path in paths],
            "sample_count": len(dataset),
            "raw_columns": columns,
            "samples": rows,
        }
        _write_json(os.environ["CUDA19_DATASET_RECEIPT"], receipt)
        return train_datasets, val_datasets

    sft_module.get_cached_dataset = observed


def _register_update_callback():
    from swift.callbacks import TrainerCallback, callbacks_map

    receipt_path = Path(os.environ["CUDA19_TRAIN_RECEIPT"])

    class CachedDatasetAuditCallback(TrainerCallback):
        def __init__(self, args, trainer):
            self.trainer = trainer
            self.receipt = {
                "callback_loaded": True,
                "losses": [],
                "optimizer_steps": [],
            }

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            model = model or self.trainer.model
            if not model:
                raise AssertionError("public Trainer has no model at train begin")
            trainable = [p for p in model.parameters() if p.requires_grad]
            if not trainable:
                raise AssertionError("no trainable parameters")
            if any(p.device.type != "cuda" for p in trainable):
                raise AssertionError("trainable parameters are not resident on CUDA")
            # Swift's public cached format stores raw messages and lengths.
            # SFT wraps it in LazyLLMDataset and tokenizes on item access, so
            # audit the exact dataset instance the Trainer will consume.
            train_dataset = self.trainer.train_dataset
            expected_count = int(os.environ["CUDA19_EXPECTED_SAMPLE_COUNT"])
            if len(train_dataset) != expected_count:
                raise AssertionError(f"trainer dataset length {len(train_dataset)} != {expected_count}")
            rows = []
            for index in range(len(train_dataset)):
                row = train_dataset[index]
                input_ids = np.asarray(row["input_ids"], dtype=np.int64)
                labels = np.asarray(row["labels"], dtype=np.int64)
                supervised = int(np.count_nonzero(labels != -100))
                if input_ids.ndim != 1 or len(input_ids) == 0 or supervised == 0:
                    raise AssertionError(f"empty or malformed tokenized sample at index {index}")
                rows.append({
                    "index": index,
                    "input_ids_sha256": _array_sha256(input_ids),
                    "labels_sha256": _array_sha256(labels),
                    "input_tokens": int(len(input_ids)),
                    "supervised_tokens": supervised,
                })
            dataset_receipt = json.loads(Path(os.environ["CUDA19_DATASET_RECEIPT"]).read_text())
            dataset_receipt.update({"tokenized_dataset_type": type(train_dataset).__name__,
                                    "tokenized_columns": ["input_ids", "labels"],
                                    "samples": rows})
            _write_json(os.environ["CUDA19_DATASET_RECEIPT"], dataset_receipt)
            self.model = model
            self.before = _trainable_hashes(model)
            source_root = Path(os.environ["CUDA19_SOURCE_ROOT"]).resolve()
            installed_swift = {}
            for relative in (
                "swift/pipelines/export/cached_dataset.py",
                "swift/pipelines/train/sft.py",
                "swift/pipelines/utils.py",
            ):
                installed_path = Path(importlib.import_module(
                    relative[:-3].replace("/", ".")).__file__).resolve()
                source_path = source_root / relative
                if _file_sha256(installed_path) != _file_sha256(source_path):
                    raise AssertionError(f"installed Swift source differs from pin: {relative}")
                installed_swift[relative] = {
                    "path": str(installed_path),
                    "sha256": _file_sha256(installed_path),
                }
            training_tools = Path(__file__).resolve().parents[1] / "training"
            sys.path.insert(0, str(training_tools))
            from protocol_runtime import framework_identity

            actual_core_commit = os.environ["CUDA19_ACTUAL_CORE_COMMIT"]
            framework = framework_identity(pin=actual_core_commit)
            self.receipt.update({
                "device": str(trainable[0].device),
                "trainable_tensor_count": len(trainable),
                "trainable_element_count": sum(p.numel() for p in trainable),
                "before_trainable_sha256": self.before,
                "installed_swift_modules": installed_swift,
                "declared_core_pin": os.environ["CUDA19_DECLARED_CORE_PIN"],
                "actual_core_pin_matches_declaration": (
                    actual_core_commit == os.environ["CUDA19_DECLARED_CORE_PIN"]
                ),
                "framework_identity": framework,
            })
            self.previous = self.before
            _write_json(receipt_path, self.receipt)

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            loss = logs.get("loss")
            if loss is not None:
                value = float(loss)
                if not np.isfinite(value):
                    raise AssertionError("training loss is not finite")
                self.receipt["losses"].append({"step": int(state.global_step), "loss": value})
            grad_norm = logs.get("grad_norm")
            if grad_norm is not None:
                value = float(grad_norm)
                self.receipt.setdefault("grad_norms", []).append({
                    "step": int(state.global_step),
                    "value": value if np.isfinite(value) else str(value),
                    "finite": bool(np.isfinite(value)),
                })
            _write_json(receipt_path, self.receipt)

        def on_step_end(self, args, state, control, **kwargs):
            self.receipt["optimizer_steps"].append(int(state.global_step))
            current = _trainable_hashes(self.model)
            changed = [name for name in self.previous if self.previous[name] != current.get(name)]
            self.receipt.setdefault("step_parameter_changes", []).append({
                "step": int(state.global_step),
                "changed_tensors": changed,
            })
            self.previous = current
            _write_json(receipt_path, self.receipt)

        def on_train_end(self, args, state, control, **kwargs):
            after = _trainable_hashes(self.model)
            changed = [name for name in self.before if self.before[name] != after.get(name)]
            self.receipt.update({
                "global_step": int(state.global_step),
                "after_trainable_sha256": after,
                "changed_trainable_tensors": changed,
            })
            _write_json(receipt_path, self.receipt)
            expected_steps = int(os.environ["CUDA19_MAX_STEPS"])
            if state.global_step != expected_steps:
                raise AssertionError(f"global_step {state.global_step} != {expected_steps}")
            if not changed:
                raise AssertionError("no trainable parameter changed")
            if not self.receipt["losses"]:
                raise AssertionError("Trainer emitted no loss logs")

    callbacks_map["cuda19_cache_audit"] = CachedDatasetAuditCallback


_audit_cached_dataset()
_register_update_callback()
