# LMDeploy dataset control

Apply `dataset-kv.patch` with `git apply --unidiff-zero` only to a disposable
ff512877 source copy for `tests/deploy/test_dataset.py::test_lmdeploy`.
The original SHA-256 of `swift/arguments/infer_args.py` is
`dc4dfda4af80e80ed375c09c11347a2ddfa7ed493d8b3fe3e974fca88c7b12ac`.
The scoped copy has digest
`91098fb6b2eb1090c4448653dfdfed20c9879402a1a154c8b83caa13e54d1dd8`.

Step 311470.0 used the existing dataset field compatibility patch from
`../astra3_eager/dataset.patch` and this LMDeploy cache fraction change.
It used native PyTorch 2.5.1+cu124, LMDeploy 0.7.1 and Transformers 4.48.3.
The vLLM eager wrapper does not apply to this control. The private launcher
checked 1,000 replies for nonempty choices. The original test stayed intact.
