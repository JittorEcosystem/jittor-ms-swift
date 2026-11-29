import os
import runpy
import sys
from pathlib import Path

def configure_dataset_worker():
    # Datasets uses a separate multiprocess pool with dill serialization.
    for name in tuple(os.environ):
        if name.startswith("JT_NCCL_") or name in {
            "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
            "JITTOR_USE_CUDA", "JT_BACKEND",
        }:
            os.environ.pop(name, None)
    work_root = Path(os.environ["RUN_ROOT"])
    os.environ["JITTOR_HOME"] = str(work_root / "worker-jittor-cache")
    os.environ["JITTOR_TORCH_RUNTIME_ROOT"] = str(work_root / "worker-jittor-runtime")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JT_USE_CUDA"] = "0"
    sys.path[:0] = [str(Path(__file__).resolve().parent / name) for name in ("zero3-tf52", "python-zero3", "compat-candidate")] + [os.environ["SWIFT_SOURCE"]]
    from zero3_torch_types import install
    install()


def run_training():
    import multiprocess

    import multiprocess.spawn

    multiprocess.set_start_method("spawn")
    multiprocess.set_executable(str(Path(os.environ["RUN_ROOT"]) / "dataset-cpu-python"))
    get_preparation_data = multiprocess.spawn.get_preparation_data
    rank_script = str(Path(__file__).resolve())

    def dataset_preparation_data(name):
        data = get_preparation_data(name)
        # runpy temporarily sets __main__ to Swift's script while it trains.
        # Dataset children need the rank wrapper's initialization instead.
        data.pop("init_main_from_name", None)
        data["init_main_from_path"] = rank_script
        root = Path(os.environ["RUN_ROOT"])
        excluded = (root / "cache/jittor/torch-shim", root / "event-queue-core",
                    root / "mixed-jittor-shim", root / "worker-jittor-runtime")
        data["sys_path"] = [str(root / "mixed-jittor-shim"), *(
            entry for entry in data["sys_path"]
            if not any(Path(entry).resolve().is_relative_to(path.resolve()) for path in excluded)
        )]
        data["sys_path"].append(str(root / "event-queue-core"))

        return data

    multiprocess.spawn.get_preparation_data = dataset_preparation_data
    from jittor_adapters.deepspeed import arm

    assert arm()
    import jittor
    jittor.flags.cpu_mem_limit = 80 * 1024**3
    assert jittor.flags.cpu_mem_limit == 80 * 1024**3
    print("ZERO3_JITTOR_HOST_ALLOCATOR_LIMIT_BYTES", jittor.flags.cpu_mem_limit, flush=True)
    root = Path(__file__).resolve().parent
    dependency_root = root / "zero3-tf52"
    from zero3_torch_types import install
    install()
    sys.path[:0] = [str(dependency_root), str(root / "python-zero3"), os.environ["SWIFT_SOURCE"]]
    import transformers
    assert transformers.__version__ == "5.2.0", (transformers.__version__, transformers.__file__)
    assert transformers.AutoConfig.for_model("qwen3_vl_moe").model_type == "qwen3_vl_moe"
    print("ZERO3_RANK_TRANSFORMERS", transformers.__version__, transformers.__file__, flush=True)
    from zero3_grouped_mm_probe import run as probe_grouped_mm
    probe_grouped_mm()
    from zero3_liger_probe import run as probe_liger_loss
    probe_liger_loss()
    from zero3_liger_external_parameter import install as install_liger_weight
    install_liger_weight()
    from zero3_checkpoint_inputs import install as install_checkpoint_inputs
    install_checkpoint_inputs(root / "models/Qwen/Qwen3-VL-30B-A3B-Instruct")
    entrypoint = Path(os.environ["SWIFT_SOURCE"]) / "swift/cli/sft.py"
    sys.argv[0] = str(entrypoint)
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__mp_main__":
    configure_dataset_worker()
elif __name__ == "__main__":
    run_training()
