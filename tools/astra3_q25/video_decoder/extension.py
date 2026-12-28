from jittor_vllm.worker import RuntimeEvidenceExtension

class VideoExtension(RuntimeEvidenceExtension):
    def install_video_prefill(self):
        from decoder_profile import enable
        model = self.get_model()
        decoder = model.language_model.model
        saved = {}
        def save(obj):
            saved[id(obj)] = (obj, obj.forward)
        save(decoder.norm)
        for block in decoder.layers:
            save(block.input_layernorm)
            save(block.post_attention_layernorm)
            save(block.self_attn.rotary_emb)
            save(block.self_attn.attn.impl)
        original = decoder.forward
        def first_forward(*args, **kwargs):
            try:
                enable(model, 'tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video')
                return original(*args, **kwargs)
            finally:
                for obj, forward in saved.values():
                    obj.forward = forward
                decoder.forward = original
                print('VIDEO_PREFILL_RESTORED',len(saved),flush=True)
        decoder.forward = first_forward
        return len(decoder.layers)
