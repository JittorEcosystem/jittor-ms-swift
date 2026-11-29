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
    work_root = Path(os.environ.get("RUN_ROOT", Path(__file__).resolve().parent))
    os.environ["JITTOR_HOME"] = str(work_root / "worker-jittor-cache")
    os.environ["JITTOR_TORCH_RUNTIME_ROOT"] = str(work_root / "worker-jittor-runtime")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JT_USE_CUDA"] = "0"
    sys.path[:0] = [str(Path(__file__).resolve().parent / "python"), os.environ["SWIFT_SOURCE"]]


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
    import jittor as jt
    assert jt.flags.async_execution == 0
    print("MIXED_TRAIN_ASYNC_EXECUTION", jt.flags.async_execution, flush=True)

    dependency_root = Path(__file__).resolve().parent / "python"
    sys.path[:0] = [str(dependency_root), os.environ["SWIFT_SOURCE"]]
    import transformers
    assert transformers.__version__ == "4.57.6", (transformers.__version__, transformers.__file__)
    assert transformers.AutoConfig.for_model("qwen3_vl").model_type == "qwen3_vl"
    print("MIXED_RANK_TRANSFORMERS", transformers.__version__, transformers.__file__, flush=True)
    from mixed_vision_serial_frozen import install
    install()
    from mixed_zero2_finite_probe import install as install_finite_probe
    from mixed_zero2_spike_probe import install as install_spike_probe
    install_finite_probe()
    install_spike_probe()

    entrypoint = Path(os.environ["SWIFT_SOURCE"]) / "swift/cli/sft.py"
    sys.argv[0] = str(entrypoint)
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__mp_main__":
    configure_dataset_worker()
elif __name__ == "__main__":
    run_training()
