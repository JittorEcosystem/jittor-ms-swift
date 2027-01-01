# XComposer 2.5 image branch

The [original configuration](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) remains open. Native step 311375.0 reported four missing video projector tensors and two missing final vision normalization tensors. The two normalization tensors in the separate CLIP weights contain nonfinite values.

The [image profile](xcomposer-image-327213.json) retained the original image, main checkpoint and assertion. Both backends loaded the visual encoder from the main checkpoint and selected the same hidden layer. Both omitted the video projector and final normalization. A Swift copy corrected positional dtype binding and the loader return value. The candidate used constant padding for PIL images.

Native 326912.0 and Jittor 327213.0 each passed one pytest with Transformers 4.48.3 on one RTX 4090. All 24 generated tokens matched across backends. Both templates identified a cat. Candidate fallbacks were zero. All 942 parameters matched. Digests differed for 96 rotary buffers across 32 layers. Masks matched, while both image embedding digests differed. Across the four calls, 681, 2,124, 243 and 14,148 scores exceeded 0.01 + 0.01 times the absolute native value. This profile earns no original or numerical credit.
