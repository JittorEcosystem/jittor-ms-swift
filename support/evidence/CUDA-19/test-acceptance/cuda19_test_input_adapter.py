"""Offline-only input adapter for the unchanged pinned upstream pytest node."""
import os

class InputAdapter:
    original = None
    def pytest_runtest_setup(self, item):
        if item.name != "test_export_cached_dataset":
            return
        import swift
        self.original = swift.ExportArguments
        original = self.original
        expected_model = "Qwen/Qwen2.5-7B-Instruct"
        expected_dataset = "swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT"
        def adapted(*args, **kwargs):
            if kwargs.get("model") != expected_model or kwargs.get("dataset") != expected_dataset:
                raise AssertionError("pinned upstream input literals changed; adapter refuses to run")
            kwargs["model"] = os.environ["CUDA19_TEST_MODEL"]
            kwargs["dataset"] = os.environ["CUDA19_TEST_DATASET"]
            kwargs["output_dir"] = os.environ["CUDA19_TEST_OUTPUT"]
            return original(*args, **kwargs)
        swift.ExportArguments = adapted
        print("ADAPTATION: preserved upstream test function and export_main call; substituted only offline local model, fixed 4-row dataset, and isolated output_dir")
    def pytest_runtest_teardown(self, item, nextitem):
        if self.original is not None:
            import swift
            swift.ExportArguments = self.original
            self.original = None
