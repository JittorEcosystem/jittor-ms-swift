# Qwen2-Audio HF input interface

This adapter declares input compatibility only for Swift4.5.2 and Transformers4.57.6.
The original Swift ModelMeta requirement `transformers>=4.45,<4.49` and its warning
remain unchanged. The SDK adapter does not claim that this old requirement, the
default SDK dependency closure, a complete model workflow or a device is qualified.

The original Qwen2AudioTemplate still runs its original `_encode`, complete audio
loading and Torch Whisper feature extraction. An explicit SDK runtime context uses
Swift's public `register_template(..., exist_ok=True)` to register a subclass of
the original template. The original class and `_data_collator` remain unchanged.
The subclass expands encoded audio placeholders using the HF Processor integer
rule and keeps labels, loss_scale and existing token masks aligned. Prompt text,
complete waveform, feature tensors, model, AvgPool, attention, cache and original
assertions remain unchanged. Stock downstream code still constructs batch padding,
position_ids and cache_position.

429 valid feature frames become215 convolution positions and107 audio tokens.
The original36-token input therefore becomes142 tokens before generation initializes
its cache positions. Correctly expanded spans remain unchanged; zero/multiple audio
regions and different lengths are handled separately. Inconsistent spans, premature
position fields and unsupported versions are rejected rather than cropping a mask.

Ordinary import of `jittor_ms_swift.audio_inputs` does not import tensor libraries or
change the template registry. Entering `qwen2_audio_processor_inputs()` requires a
genuine installed module whose bytes and length match its owning RECORD. PEP610,
METADATA and RECORD provenance are recorded. A raw uninstalled checkout is not a
valid module owner. A Native arm using only the pure frontend must not claim the
default SDK Core dependency closure. An independent small wheel, if selected, must
be built normally from the same source without rewriting a produced METADATA file.

The context preserves the exact original TemplateMeta object and changes only
template_cls on a copy. The last concurrent/nested lease restores the original via
the public API. The subclass calls the original `_encode` once and marks the input
cache version. Exception cleanup does not overwrite a foreign registration. A fork
child resets inherited registration and enters its own verified runtime context;
the original early spawn gate is retained.

Host fixtures verify input and registry contracts only. Root must separately run
the genuine original Processor, unchanged left/right padding collator, generation
prefill/decode and complete official App under the new source, installed provenance
and fresh authentication. The previous Native language-model failure cannot serve
as complete scenario credit; the next actual workflow requires two new complete arms.

The shared runtime opts in only with `JITTOR_SWIFT_AUDIO_INPUTS=1`. Unset or `0`
preserves the original yield without importing this SDK module or registering a
template. Other values are configuration errors. Both roles must declare the
same explicit selector in their actual task manifest. Enabled records retain the
selector, module, installed owner, exact versions and registry lifecycle.
