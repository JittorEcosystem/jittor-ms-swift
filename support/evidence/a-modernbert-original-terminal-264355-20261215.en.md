# A ModernBERT: first failure and recovery for264355.0

Original `tests/train/test_cls.py::test_bert`, pinned MS-Swift ff512877 and Candidate core/compat c9f110a. Step264355.0 ran on qh06 with one actual RTX4090; the receipt records its UUID. It failed3:0 after7m04s, before original test collection/training. No L1/L3/L2/L4 pass is granted.

A private cold cache compiled248core units, and the public tensorboard factory returned a genuine tensorboardX writer that wrote an event file. The first error is missing `flash_attn.layers` while importing ModernBERT in pytest_sessionstart. Independently accepted Native263929.0 actually used SDPA. Candidate has no genuine installed FlashAttention, but the public shim publishes a Flash package and version metadata, causing Transformers to enter an additional import branch. This is not numerical divergence, OOM or training failure.

An independent Mac audit matches all12retained files,3674797bytes, against their sizes/hashes. Physical cache archiving copied about58.8MiB, but libcuda_extern.so RPATH still references allocation-local /dev/shm. The archive explicitly reports blocked_scratch_ELF_reference. It does not prove future loading/cache hits and will not be restored blindly.

A minimal public configuration proposal awaits confirmation under the latest conversation AGENTS: an explicit job option omits the bundled Flash package and metadata together, preserving defaults and matching Native noFlash/SDPA. No upstream source, original test, SDPA mathematics,990microsteps,248updates,five checkpoints or final inference change. No task-private monkeypatch. Production source is unchanged pending confirmation.

A remains43GPU complete/65remaining and14/22CPU complete. The native Goal display remains blocked; this window resumed execution under the latest authorization, tracked separately. [Terminal/archive evidence](a-modernbert-original-terminal-264355-20261215.json).
