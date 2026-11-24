"""Preserve the CUDA BF16 addition order at LoReFT's activation split."""

import jittor as jt


class _LoReFTInputs(jt.Function):
    def execute(self, base):
        return base.clone(), base.clone(), base.clone()

    def grad(self, direct, learned, rotated):
        gradients = tuple(part for part in (direct, learned, rotated) if part is not None)
        if not gradients:
            return None
        with jt.flag_scope(amp_reg=0, no_fuse=1):
            result = gradients[0]
            for part in gradients[1:]:
                result = result + part
        return result


def split_inputs(base):
    if not base.requires_grad:
        return base, base, base
    return _LoReFTInputs.apply(base)
