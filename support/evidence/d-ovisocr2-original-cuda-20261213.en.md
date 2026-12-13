# OvisOCR2 original official CUDA acceptance

`tests/test_align/test_template/test_vision.py::test_ovis_ocr2` passes original official L1 functional acceptance in the recorded D private runtime. Candidate **261076.0** ran on qh04 with one RTX4090. Independent Native **255065.0** is reused. Each original JUnit records one pass with zero failures, errors or skips; candidate Job and Step are COMPLETED0:0.

The pinned Swift4.5.2/ff512877 source, ATH-MaaS/OvisOCR2 revision31d93d3981cc93eca8b1ccd05afead7a0ffd122d, original PNG, BF16, full prompt and max_tokens4096 are unchanged. All933 input token IDs match Native. Three model/template/is_thinking assertions and the exact480-character complete OCR assertion pass. All473 parameters are BF16 on cuda:0, fallback0, peak allocation1,861,766,144bytes. Actual GPU UUID:GPU-3c43713b-3ee9-956f-d6cd-95e55d2cdfea.

The previously accepted D core and CPU image-resize bridge are reused with no new core source modification. Only byte-identical original media replaces the download; model inference mathematics is Jittor CUDA. The original case/helper AST matches ff512877. This adds only original L1 evidence and preserves complete-node counts and prior D/GOT records.

The intentional first-prefill stop is diagnostic only; its JUnit is retained separately from the passing complete original. Pixels and first token19479 match, while Conv3d, vision-block and logits differences remain. No full-model numerical L2, training/L3, L4 or default-installation certification is claimed. The original requires no performance threshold. Allocation elapsed time includes cold compilation and cache archiving and is scheduling evidence only.

[Machine-readable evidence](d-ovisocr2-original-cuda-20261213.json) · [SHA manifest](../replay/D-ovisocr2-original-20261213/manifest.json) · [GPU-free acceptance audit](../replay/D-ovisocr2-original-20261213/audit_original_acceptance.py)
