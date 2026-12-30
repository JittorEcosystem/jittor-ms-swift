# Qwen/Qwen2-Audio-7B-Instruct app startup

Native 262932.0 and Jittor 273962.1 each ran `tests/app/test_app.py::test_audio` on one RTX 4090 on cscg-qh04. Sampled peak memory was 16534 and 15345 MiB respectively. Both /v1/models and the local Gradio page returned HTTP 200 on each backend. Page sizes were 70183 and 70183 bytes. Both interfaces closed and each JUnit report recorded one pass.

The first candidate step 273962.0 exited 3:0 before model loading after rebuilding jit_utils. On restart the parent and deployment child both verified the Jittor compatibility layer and CUDA device. The job and 273962.1 completed with exit 0:0. The candidate reported a semaphore cleanup warning at shutdown.

The original case covers startup. The plugin closes the real interface once reachable to bound its interactive wait. No inference prompt was sent. Generation quality, training and performance were outside scope. See [devices and evidence hashes](g-app-audio-20261217.json).
