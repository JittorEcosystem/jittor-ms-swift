# Installation and usage

[中文](quickstart.md) · [README](../README.en.md)

This repository provides a pinned integration recipe and validation tools. **Swift currently requires no private patch or placeholder adapter registration.** Retain official `swift sft`, `swift rlhf`, `SwiftSft` and tuner APIs. Use Python 3.11 and Jittor's C++ prerequisites; provision accelerator SDKs separately.

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-ms-swift}"
python3.11 -m venv "$STATE/jittor-env"
source "$STATE/jittor-env/bin/activate"
python -m pip install '.[test]'
python -m pip check
jittor-torch-shim
jittor-torch-shim --check
python -c 'from jittor_ms_swift import check_versions; print(check_versions())'
```

Install dependencies before deploying the candidate frontend. Swift is built from a pinned official commit and its installed source files are verified. Create a separate native PyTorch oracle environment with the same source/dependencies and no shim:

```bash
python3.11 -m venv "$STATE/oracle-env"
"$STATE/oracle-env/bin/python" -m pip install 'torch==2.11.0' 'numpy==1.26.4' 'pyarrow==19.0.1' 'datasets==3.6.0' 'transformers==4.56.2' 'peft==0.17.1' 'accelerate==1.10.1' 'trl==0.26.2' pytest==7.4.4 'ms-swift @ https://codeload.github.com/modelscope/ms-swift/tar.gz/ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
"$STATE/oracle-env/bin/python" -m pip check
```

The Torch example targets CPU; GPU environments need a platform-appropriate native Torch build and dependency checks. This recipe pins **TRL 0.26.2**. Do not mix an environment targeting a different `jittor-trl` release into it. Tools reject incompatible versions or actual Swift files.

Read [support](support.en.md) and [official tutorials](upstream-guide.en.md). The [benchmark guide](benchmarks.en.md) prepares offline tiny inputs in native Torch for a real training attempt. CPU is default; request CUDA explicitly with `--device cuda`; GPU allocation belongs to the scheduler or `CUDA_VISIBLE_DEVICES`. Keep raw evidence, trainer output and caches under external `$STATE`; no separate `JITTOR_HOME` override is required.

[Fixed framework installation integration](framework-pin-rollout-20261216.en.md), limited to installation and imports without GPU execution.
