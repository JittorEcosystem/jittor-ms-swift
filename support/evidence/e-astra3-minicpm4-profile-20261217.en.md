# MiniCPM4 repaired profile

## CUDA v2 verification with the repaired template

[Native and candidate receipts](minicpm-native-324267.json) · 324267.0 (cscg-qh04) / 274291.1 (cscg-qh09). Each used one RTX 4090. Both passed the original Swift and Jinja response equality assertion with zero candidate fallbacks. Both runs used matching sets of 13 model files and 532 Swift files. The test file matches ff512877. Only template/base.py changed to handle the initial token and spacing before past assistant messages. Native step 304618.0 failed with the original template. Step 304635.0 called extracted functions directly. All four native pytest replies matched that earlier control. Both backends greeted the user identically. The second request contained only the text `<image>这是什么` without an attachment. Both asked for clarification in different words. The test checks text equality and has no training, recovery or performance requirement. Only template functionality is credited. Numerical and performance counts are unchanged.

## Earlier records

`tests/test_align/test_template/test_llm.py::test_minicpm` · `OpenBMB/MiniCPM4-0.5B` · [0b098d80](https://github.com/King-Wood-Shen/ms-swift/commit/0b098d80ad0db418129270639e9b5241473c1a5c)

Jittor passed step 274291.1 on one RTX 4090 at cscg-qh09. The default and Jinja templates each ran two turns and returned equal second replies. The test file, seed 42, temperature 0 and 128-token limit were unchanged. The plugin supplied main-entry imports and hash-verified offline assets. Of 532 Swift files checked before and after execution, only `swift/template/base.py` differed from ff512877. Fallback remained zero.

The original 273830.0 lacked generate. With Jittor module metadata fix 24b800ba, 273907.0 timed out in Jinja. This profile keeps that Jittor revision and adds only BOS and the space before historical assistant text for MiniCPM in Swift.

Historical PyTorch step 247885.0 used a different source tree and serves only as context. This functional result is separate from pinned coverage and establishes neither cross-backend numerical parity nor performance. See [device, receipts and original failure digests](e-astra3-minicpm4-profile-20261217.json).

PyTorch step `304635.0` passed the original assertions on one GPU with the same repaired template, generating two responses per template. Jittor step `274291.1` was reused. The test compares Swift and Jinja within each framework. Cross-framework L2 remains unverified. The pinned PyTorch response assertion failed in `304618.0`.
