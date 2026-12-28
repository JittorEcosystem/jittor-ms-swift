# Qwen3-4B

These checks use the archived 257281.0 native reference and 278082.0 candidate traces. They never regenerate a reply. Run audit.py and finite.py with NumPy before scheduling. BASE contains the published a-astra2-qwen3-4b-profile-20261219.json as evidence.json. A contains the native evidence tree, Q the candidate archive, ROOT the upstream source tree and MODEL the pinned snapshot.

Run rotary.py check with the Jittor candidate environment, Transformers 4.56.2 and no GPU. The independently built SLEEF xpowf library in ../mac2-guard26/standalone.so must match the pinned digest. This script installs an initializer for the single configuration in this process only. Run rotary.py without arguments on one RTX 4090 with OUT pointing to an empty result directory. Both paths must reproduce their archived frequency digests and match throughout the recorded BF16 position range. This check alone cannot establish end-to-end acceptance.
