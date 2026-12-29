# Vision template token comparison

All 64 recorded input ID sequences matched across 34 pairs of runs. Generated IDs matched in 46 of 64 sequences. In 22 tests every recorded sequence matched. The comparison reuses the original logs and preserves the assertions and outcomes of each profile. It does not verify pixels, loaded model state, scores or performance. No L2 or pinned acceptance was added.

Each step used one GPU and exited with code 0. Entries follow log order. Numbers give the first differing token position, starting at 1. A check mark means the entire sequence matched.

[Digests and lengths](vision-template-ids-20261229.json)

| Test and profile | Native Step | Jittor Step | First difference by sequence |
|---|---|---|---|
| [`test_deepseek_janus`](f-astra3-janus-pro-cu13-profile-20261219.en.md) | `278103.0` | `278399.0` | ✓ |
| [`test_deepseek_ocr`](f-astra3-deepseek-ocr-profile-20261219.en.md) | `274299.0` | `277991.0` | ✓ |
| [`test_deepseek_ocr_2`](f-astra3-deepseek-ocr-2-profile-20261218.en.md) | `276101.0` | `276486.0` | ✓ |
| [`test_doc_owl2`](f-astra3-docowl2-attention-profile-20261219.en.md) | `278338.0` | `278567.0` | ✓, ✓ |
| [`test_dots_ocr`](f-astra3-dots-ocr-profile-20261218.en.md) | `275359.0` | `275802.0` | 1, 1 |
| [`test_gemma3_vision`](f-astra3-gemma3-vision-profile-20261218.en.md) | `276152.0` | `276281.0` | 65, 30 |
| [`test_gemma3n`](f-astra3-gemma3n-profile-20261220.en.md) | `282507.0` | `282962.0` | 42 |
| [`test_gemma4`](f-astra3-gemma4-vision-profile-20261218.en.md) | `276674.0` | `277336.0` | 33 |
| [`test_glm_ocr`](f-astra3-glm-ocr-profile-20261220.en.md) | `281890.0` | `282807.0` | ✓ |
| [`test_glyph`](f-astra3-glyph-profile-20261219.en.md) | `277580.0` | `277890.0` | 52, 52 |
| [`test_hunyuan_ocr`](f-astra3-hunyuanocr-profile-20261218.en.md) | `275348.0` | `275444.0` | ✓, ✓ |
| [`test_interns1`](f-astra3-intern-s1-mini-profile-20261218.en.md) | `276181.0` | `276401.0` | ✓, ✓ |
| [`test_internvl3_8b`](b-astra2-internvl3-8b-profile-20261218.en.md) | `249391.0` | `277208.0` | ✓, ✓, ✓, ✓ |
| [`test_keye_vl`](f-astra3-keye-vl-profile-20261219.en.md) | `277854.0` | `277911.0` | 17, 17 |
| [`test_keye_vl_1_5`](f-astra3-keye-vl-15-image-profile-20261219.en.md) | `276045.0` | `278096.0` | ✓ |
| [`test_llava`](f-astra3-llava-next-profile-20261218.en.md) | `276932.0` | `277314.0` | ✓, ✓ |
| [`test_llava_hf`](f-astra3-llava-hf-profile-20261218.en.md) | `276791.0` | `277165.0` | ✓, ✓, ✓, ✓ |
| [`test_llava_onevision1_5`](f-astra3-llava-onevision-15-profile-20261218.en.md) | `276302.0` | `276722.0` | ✓, ✓ |
| [`test_medgemma3_vision`](f-astra3-medgemma3-vision-profile-20261219.en.md) | `276373.0` | `277723.0` | ✓, ✓ |
| [`test_minicpmv`](f-astra3-minicpm-v-4-profile-20261218.en.md) | `276115.0` | `276631.0` | 28 |
| [`test_mplug_owl3`](f-astra3-mplug-owl3-profile-20261219.en.md) | `276839.0` | `277572.0` | ✓, ✓, ✓, ✓ |
| [`test_ovis1_6_llama3`](f-astra3-ovis16-siglip-profile-20261219.en.md) | `278205.0` | `278902.0` | ✓, ✓ |
| [`test_ovis2`](f-astra3-ovis2-ordered-rms-profile-20261219.en.md) | `278141.0` | `278701.0` | ✓ |
| [`test_paddle_ocr_1_5`](f-astra3-paddleocr-vl15-profile-20261220.en.md) | `281891.0` | `282659.0` | ✓ |
| [`test_paligemma`](f-astra3-paligemma-profile-20261218.en.md) | `276173.0` | `276321.0` | ✓ |
| [`test_paligemma2`](f-astra3-paligemma2-profile-20261220.en.md) | `281911.0` | `281915.0` | ✓ |
| [`test_phi3_vision`](f-astra3-phi35-vision-profile-20261218.en.md) | `276141.0` | `276841.0` | ✓, ✓, 2, 6 |
| [`test_phi4_vision`](f-astra3-phi4-vision-profile-20261219.en.md) | `276767.0` | `278044.0` | ✓, ✓ |
| [`test_qwen2_5_vl_batch_infer`](f-astra3-qwen25-vl-batch-profile-20261219.en.md) | `277556.0` | `277951.0` | 59, ✓ |
| [`test_qwen3_vl`](f-astra3-qwen3-vl-profile-20261218.en.md) | `271505.0` | `276128.0` | 4, 4 |
| [`test_sailvl2`](f-astra3-sailvl2-cudnn19-profile-20261219.en.md) | `278138.0` | `278472.0` | 100 |
| [`test_sensenova_si`](f-astra3-sensenova-si-profile-20261218.en.md) | `276959.0` | `277333.0` | ✓, ✓, ✓, ✓ |
| [`test_ui_tars`](f-astra3-ui-tars-profile-20261218.en.md) | `275432.0` | `275619.0` | ✓, ✓ |
| [`test_unlimited_ocr`](f-astra3-unlimited-ocr-profile-20261219.en.md) | `275395.0` | `278000.0` | 27 |
