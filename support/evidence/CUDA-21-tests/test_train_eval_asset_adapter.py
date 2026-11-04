"""CUDA-21 test adapter: replace only uncached original model/dataset inputs.

The upstream test file, test function, training/eval kwargs and assertions remain
unchanged. This pytest plugin maps those two inputs to already-cached local assets.
"""
import os


def pytest_configure(config):
    import swift

    upstream_sft_arguments = swift.SftArguments

    def adapted_sft_arguments(*args, **kwargs):
        expected_model = 'Qwen/Qwen2.5-0.5B-Instruct'
        expected_dataset = ['AI-ModelScope/alpaca-gpt4-data-zh#100']
        if kwargs.get('model') != expected_model or kwargs.get('dataset') != expected_dataset:
            raise RuntimeError('test inputs changed; refusing implicit test adaptation')
        local_model = os.environ['CUDA21_LOCAL_MODEL']
        local_dataset = os.environ['CUDA21_LOCAL_DATA']
        kwargs['model'] = local_model
        kwargs['dataset'] = [local_dataset]
        kwargs['output_dir'] = os.environ['CUDA21_TEST_OUTPUT_DIR']
        # The pinned CUDA shim intentionally rejects its silent TensorBoard stub.
        # Disable only optional event reporting; optimizer and EvalScope behavior stay unchanged.
        kwargs['report_to'] = []
        print('CUDA21_TEST_ASSET_ADAPTER: model=%s dataset=%s output_dir=%s' %
              (local_model, local_dataset, kwargs['output_dir']))
        return upstream_sft_arguments(*args, **kwargs)

    swift.SftArguments = adapted_sft_arguments
