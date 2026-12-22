# 文本与多模态回归 / Text and multimodal regression

`ff512877` · `tests/train/test_multilabel.py`

## `test_reg_llm`

使用 283961.0 的首步归档梯度和相同初值，保留 BF16 评分头。原生 285525.0（cscg-qh09，6 秒）与 [ddb6323e4](https://github.com/King-Wood-Shen/jittor/commit/ddb6323e4de6ccf983ca60b74aac7100d9cde3ae) 的 290234.0（cscg-qh04，466 秒）各使用一张 RTX 4090。裁剪范数均为 536.2437744140625，裁剪后梯度哈希相同。更新后 393 份参数及 786 份动量逐值相同，候选无回退。

The first update used archived gradients from 283961.0, identical initialization and a BF16 score head. Native step 285525.0 (cscg-qh09, 6 seconds) and Jittor ddb6323e4 step 290234.0 (cscg-qh04, 466 seconds) used one RTX 4090 each. Both clipping norms were 536.2437744140625 and the clipped gradients had identical hashes. All 393 updated parameter tensors and 786 moment tensors matched exactly with no candidate fallback.

## `test_reg_mllm`

固定 285865.0 的投影输出梯度和 LoRA 输入。287364.0 的第 26 层联合输入梯度有 11 个值不同。显式选择 cuBLAS 时，[fb095f98e](https://github.com/King-Wood-Shen/jittor/commit/fb095f98e320754c96e899e1f0230f35b7758bb9) 在带偏置的 BF16 线性层反向中保留原权重布局。290224.0（cscg-qh15，单张 RTX 4090，568 秒）通过两项 CUDA 回归。三个独立投影的输入梯度和从第 26 层传回第 25 层的七个观测均逐值一致，无回退。两项受控回放均未验证完整的 25 步训练。

With output gradients and LoRA inputs fixed to 285865.0, step 287364.0 differed at 11 values in the combined layer 26 input gradient. Under explicit cuBLAS selection, fb095f98e preserves the original weight layout for the input gradient of a biased BF16 linear layer. Step 290224.0 (cscg-qh15, one RTX 4090, 568 seconds) passed two CUDA regressions. All three individual projection input gradients and seven observations through the backward pass from layer 26 to layer 25 matched exactly with no fallback. Both controlled replays leave full 25-step training unverified.

- 285525.0 report.json SHA-256 `f6d05b3b679b00459751fe6d43f0dc05adb304b4b79eebd2c8a55f60432aa7de`
- 290234.0 report.json SHA-256 `fae09962160f3a784fb07838d0ddae47c12b5cfcead81f2f313fc0f72fc61e6f`
- 287364.0 report.json SHA-256 `06b20b96e974e831e556b38e358cead6e6206be74187bf56371634bd5e65831e`
- 290224.0 report.json SHA-256 `0c57129d172a3ed7fa975b55990483e1fd9e835e64808a46d061e5f3019768b9`
- 290224.0 regression.log SHA-256 `f37317c3423dfe7dcd1fb7dfbcc8a2e7b9041068cdc6e4ce8fbef7cd33395ee9`
