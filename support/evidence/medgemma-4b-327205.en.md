# MedGemma 4B text template substitution

The weights of `google/medgemma-27b-text-it` alone exceed the capacity of one 24 GiB GPU. The copy of `tests/test_align/test_template/test_llm.py::test_medgemma3` changed only the model ID to `google/medgemma-4b-it`. It kept the text input, zero temperature, 128-token generation limit and equality assertion.

Native PyTorch 327142.0 and Jittor 327205.0 each used one RTX 4090, verified the same 16 files and passed one JUnit case. All four Swift and Jinja replies across the two backends had 579 characters and identical UTF-8 hashes. The Jittor backend recorded zero fallbacks.

The reply ended in an unfinished list item. This check covers template agreement only. Answer quality, scores and intermediate tensors remain unverified. The 27B case stays open and official counts are unchanged. [Sanitized record](medgemma-4b-327205.json)
