# Megrez-3B-Omni configuration check

## CUDA v2 pinned test

[Receipt review](megrez-omni-277131.json) confirmed the same 29-file model manifest, two image inputs and weather.wav on both backends. Both greeted the user and recognized the kitten, with different wording for the description. Each 99-character weather response to the combined image and audio request matched the original assertion exactly. Each JUnit file records one pass. The candidate had zero fallbacks. Acceptance covers the loader repair below.

The separate score comparison between native 311710.0 and candidate 311899.0 diverged at step four. The candidate timed out in the second turn. That diagnostic did not pass numerical validation. This test returns text and requires no stepwise scores, training, recovery or performance measurement. Only functional and full unit counts change.

## Earlier records

`tests/test_align/test_template/test_vision.py::test_megrez_omni` · [7c7ee2fad](https://github.com/King-Wood-Shen/jittor/commit/7c7ee2fadcde2d8fe87f4d3bc012512fa649c525) · [JSON](f-astra3-megrez-omni-profile-20261218.json) · [Swift f9ec2b8b9](https://github.com/King-Wood-Shen/ms-swift/commit/f9ec2b8b9452a0f14a8a37a45b2cf9941c83b45a)

Native step 276893.0 and Jittor step 277131.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.56.2. Sampled Jittor memory peaked at 9,750 MiB with zero fallbacks.

The original loader failed to return a model and processor pair in step 276689.0. Both runs use Swift f9ec2b8b9 to call the parent paired loader. Jittor 7c7ee2fad adds functional namespace exports and routes CHW images through batched unfold. After two turns, the original test combines an image with weather.wav and checks the entire weather description. The assertion passed. This test does not switch to Jinja.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.
