# mPLUG-Owl2.1 · CUDA L1

[tests/test_align/test_template/test_vision.py::test_mplug_owl2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L405) · [JSON](owl21-329732.json)

Native step 329591.0 and Jittor step 329732.0 each passed the original pytest node on one RTX 4090. Both retained Slurm device visibility and used the original offline weights and cat image. Both loaders registered the model configuration before loading and bound the original tokenizer to the vision processor. The vocabulary contained 151851 entries. The model computes the 12 positional buffers absent from the checkpoint using sine and cosine functions.

Candidate step 329625.0 failed before generation when a CUDA result was written through a CPU view. Step 329713.0 reproduced the failure and verified migration of registered buffer views while preserving parameter identity, buffer aliases and original storage. The final candidate ran without libtorch or backend fallback.

The single multimodal request had matching input IDs and image hashes. Both runs generated 13 tokens and correctly identified the kitten with “This is a picture of a cute kitten with big eyes.” This covers CUDA functionality only. L2 and performance remain unverified. Training, backward and recovery do not apply.
